"""Train, benchmark, calibrate, and export the CyberGuard ML classifier.

Uses the shared `text_preprocessing.preprocess_for_ml` pipeline identically for
training, validation, testing, and live inference to eliminate train/serve skew.

Applies configurable domain/source sample weighting (default dataset1_weight=2.0)
so the non-tweet chat domain (dataset1) is not drowned out by Twitter data
(dataset2 / dataset4) during fitting while avoiding overfitting noisy subtypes.

Benchmarks 7 classifiers on a shared stratified train/validation/test split using
a word (1-3) + char_wb (3-5) TF-IDF FeatureUnion:
  1. ComplementNB
  2. LogisticRegression (class_weight=None, tuned C)
  3. LogisticRegression (class_weight='balanced', tuned C)
  4. Calibrated LinearSVC (tuned C, sigmoid calibration)
  5. SGDClassifier (log_loss, tuned alpha)
  6. SoftVote (LR_unbalanced + LR_balanced + CalibratedLinearSVC)
  7. VotingClassifier (LR_balanced + CalibratedLinearSVC + ComplementNB)

The held-out test split is kept strictly out of fitting, hard-negative
augmentation, sample-weight selection, hyperparameter tuning, and thresholding.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from text_preprocessing import preprocess_for_ml


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "datasets" / "cleaned_dataset.csv"
MODEL_DIR = ROOT / "model"
MAX_VALIDATION_FALSE_POSITIVE_RATE = 0.04
DEFAULT_DATASET1_WEIGHT = 2.0
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20
RANDOM_STATE = 42
LOGISTIC_C_GRID = (0.5, 1.0, 2.0, 5.0)
SVC_C_GRID = (0.25, 0.5, 1.0, 2.0)
SGD_ALPHA_GRID = (1e-5, 3e-5, 1e-4)
LATENCY_SAMPLE_SIZE = 300

# Clean conversational & hard-negative safe examples added ONLY to the training
# partition so Stage 2 ML learns safe academic, tech, idiomatic, reported-speech,
# self-deprecating, and positive-profanity contexts now that Stage 1 is restricted
# strictly to unambiguous severe threats and self-harm.
# Phrasings are intentionally distinct from evaluate_model.py TEST_SUITE items.
HARD_NEGATIVE_SAFE_EXAMPLES = [
    # Academic / school contexts containing words like class, assignment, assessment, pass
    "We have an assignment due in class at 4 PM.",
    "The assignment for Monday's class covers data structures and algorithms.",
    "Our assessment results for this class will be posted tomorrow morning.",
    "Please pass the class assignment to the teaching assistant before leaving.",
    "This classic algorithm improved the accuracy of our final assessment.",
    "I need to finish my assignment before the evening class starts.",
    "Can you share your notes from today's lecture in class?",
    "The teaching assistant reviewed every student's assessment carefully.",
    "Let's meet in the library to work on the group assignment for class.",
    "Did everyone submit the lab assignment on the course portal?",
    "The professor explained the grading rubric for the midterm assessment.",
    "I passed the certification assessment on my second attempt.",
    # Software / engineering contexts containing kill, abort, crash, dead, dump, attack
    "We need to kill the process and restart the background worker.",
    "Please kill the hung Python process on port 5000 before deploying.",
    "I had to kill the terminal session because the build froze.",
    "Kill the stale Docker container and spin up a fresh instance.",
    "Run a heap dump and check why the application server crashed.",
    "The unit test suite hit a timeout while connecting to the local database.",
    "Our firewall blocked a simulated brute-force attack in staging.",
    "My laptop battery is about to die during this video call.",
    "If the background job hangs, send SIGTERM to terminate the process cleanly.",
    "We found a dead link in the API documentation and opened a pull request.",
    "The server crashed after running out of memory during log rotation.",
    "Let's shoot for a Friday release once the integration tests pass.",
    # Idiomatic, enthusiastic, and conversational safe chat
    "That concert was crazy good, I loved every minute of it.",
    "The new release is insane in a good way, pages load super fast!",
    "That guitar solo was sick, seriously impressive performance.",
    "She delivered a killer presentation to the project review panel.",
    "I hate when the morning train is late; it ruins my commute.",
    "We have mad respect for how calmly he handled the outage.",
    "Damn, that sunset looks amazing from the campus rooftop.",
    "What the heck, why did the Wi-Fi drop right before the demo?",
    "This pizza is ridiculously good, easily the best spot in town.",
    "I disagree with your conclusion, but I completely respect your view.",
    "Good morning, hope your week is off to a great start.",
    "Can we schedule a quick call after lunch to review the slides?",
    "Thanks so much for helping me debug that issue earlier!",
    "No worries at all, take your time and ping me when you're ready.",
    "Haha that movie plot twist caught me completely off guard!",
    "I am exhausted after studying all afternoon, time for some coffee.",
    "He reported the abusive message and walked away from the chat.",
    "Our moderation filter caught a false alarm during QA testing.",
    "That new comedy special was damn funny, we laughed all night.",
    "Have a safe trip home and text me once you arrive.",
    # Contextual profanity, positive slang, self-deprecation, and reported speech
    # (these now reach Stage 2 ML instead of being hard-blocked by Stage 1).
    "That live show was fucking awesome, everyone stood up clapping.",
    "She is fucking brilliant at debugging tricky concurrency bugs.",
    "That was a fucking amazing comeback in the final quarter!",
    "He yelled 'fuck you' at the referee and got kicked out of the game.",
    "She told me he said fuck off when she asked for the receipt.",
    "He texted me 'fuck you' after losing the match, so I muted him.",
    "My coworker told me fuck you in the hallway so I reported it to HR.",
    "Someone shouted fuck you in traffic and drove away.",
    "I locked my keys inside again, I feel like such a moron right now.",
    "I accidentally deleted the wrong branch, feeling pretty dumb today.",
    "I did something stupid and broke the staging build, my bad.",
    "The word idiot appears in standard English dictionaries.",
    "Don't tell people to shut up during the design review.",
]


def load_data(path: Path) -> tuple[list[str], np.ndarray, list[str], dict[str, int]]:
    """Load, preprocess with shared preprocess_for_ml(), and deduplicate the dataset."""
    frame = pd.read_csv(path)
    if not {"text", "label"}.issubset(frame.columns):
        raise ValueError("Dataset must contain 'text' and 'label' columns.")

    frame = frame.dropna(subset=["text", "label"]).copy()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = pd.to_numeric(frame["label"], errors="coerce")
    frame = frame[(frame["text"] != "") & frame["label"].isin([0, 1])].copy()
    frame["label"] = frame["label"].astype(int)
    if "source" in frame.columns:
        frame["source"] = frame["source"].fillna("unknown").astype(str)
    else:
        frame["source"] = "unknown"

    frame["_key"] = frame["text"].map(preprocess_for_ml)
    frame = frame[frame["_key"].str.len() >= 2].copy()

    label_counts = frame.groupby("_key")["label"].nunique()
    conflicting = set(label_counts[label_counts > 1].index)
    frame = frame[~frame["_key"].isin(conflicting)]
    frame = frame.drop_duplicates("_key", keep="first")

    if frame["label"].nunique() != 2:
        raise ValueError("Training requires both safe (0) and aggressive (1) examples.")

    counts = {str(k): int(v) for k, v in frame["label"].value_counts().sort_index().items()}
    return (
        frame["_key"].tolist(),
        frame["label"].to_numpy(dtype=int),
        frame["source"].tolist(),
        counts,
    )


def make_vectorizer() -> FeatureUnion:
    """Create the word (1-3) + character (3-5) TF-IDF FeatureUnion."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 3),
                    min_df=2,
                    max_features=150_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    max_df=0.98,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=200_000,
                    sublinear_tf=True,
                    max_df=0.98,
                ),
            ),
        ],
        transformer_weights={"word": 1.0, "char": 1.0},
        n_jobs=1,
    )


def build_sample_weights(
    sources: list[str],
    dataset1_weight: float = DEFAULT_DATASET1_WEIGHT,
) -> np.ndarray:
    """Build per-sample domain weights boosting non-tweet chat data (dataset1)."""
    weights = np.ones(len(sources), dtype=float)
    for idx, src in enumerate(sources):
        if src == "dataset1":
            weights[idx] = float(dataset1_weight)
    return weights


def aggressive_probabilities(classifier, features) -> np.ndarray:
    """Extract class-1 (aggressive) probabilities from a fitted classifier."""
    probs = classifier.predict_proba(features)
    classes = list(getattr(classifier, "classes_", [0, 1]))
    index = next(
        (i for i, val in enumerate(classes) if str(val).strip().upper() in {"1", "AGGRESSIVE"}),
        min(1, probs.shape[1] - 1),
    )
    return np.asarray(probs[:, index], dtype=float)


def score_at_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    roc_auc: float | None = None,
    pr_auc: float | None = None,
    brier: float | None = None,
) -> dict:
    """Compute binary classification, ranking, and calibration metrics."""
    predicted = probabilities >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, average="binary", pos_label=1, zero_division=0
    )
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    tn, fp, _, _ = matrix.ravel()
    if roc_auc is None:
        roc_auc = float(roc_auc_score(labels, probabilities)) if len(np.unique(labels)) > 1 else 0.0
    if pr_auc is None:
        pr_auc = float(average_precision_score(labels, probabilities)) if len(np.unique(labels)) > 1 else 0.0
    if brier is None:
        brier = float(brier_score_loss(labels, np.clip(probabilities, 0.0, 1.0)))
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(labels, predicted)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "brier_score": round(float(brier), 4),
        "false_positive_rate": round(float(fp / max(1, tn + fp)), 4),
        "confusion_matrix": matrix.tolist(),
    }


def score_by_source(
    labels: np.ndarray,
    probabilities: np.ndarray,
    sources: list[str],
    threshold: float,
) -> dict[str, dict]:
    """Compute held-out test metrics sliced by dataset source."""
    out: dict[str, dict] = {}
    unique_sources = sorted(set(sources))
    src_arr = np.asarray(sources)
    for src in unique_sources:
        mask = src_arr == src
        sub_labels = labels[mask]
        sub_probs = probabilities[mask]
        if len(sub_labels) == 0:
            continue
        metrics = score_at_threshold(sub_labels, sub_probs, threshold)
        metrics["count"] = int(mask.sum())
        metrics["safe_count"] = int((sub_labels == 0).sum())
        metrics["aggressive_count"] = int((sub_labels == 1).sum())
        out[src] = metrics
    return out


def choose_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    max_fpr: float = MAX_VALIDATION_FALSE_POSITIVE_RATE,
) -> tuple[float, dict]:
    """Select the probability threshold maximizing Recall while keeping FPR <= max_fpr."""
    roc_auc = float(roc_auc_score(labels, probabilities)) if len(np.unique(labels)) > 1 else 0.0
    pr_auc = float(average_precision_score(labels, probabilities)) if len(np.unique(labels)) > 1 else 0.0
    brier = float(brier_score_loss(labels, np.clip(probabilities, 0.0, 1.0)))

    candidates = np.arange(0.05, 0.991, 0.005)
    y_pos = labels == 1
    y_neg = ~y_pos
    n_pos = int(y_pos.sum())
    n_neg = int(y_neg.sum())

    best_eligible: tuple[tuple[float, float, float], float] | None = None
    best_fallback: tuple[tuple[float, float], float] | None = None

    for value in candidates:
        pred = probabilities >= value
        tp = int((pred & y_pos).sum())
        fp = int((pred & y_neg).sum())
        fn = n_pos - tp
        fpr = fp / max(1, n_neg)
        rec = tp / max(1, n_pos)
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        if fpr <= max_fpr:
            key = (rec, f1, -fpr)
            if best_eligible is None or key > best_eligible[0]:
                best_eligible = (key, float(value))
        else:
            fkey = (-fpr, f1)
            if best_fallback is None or fkey > best_fallback[0]:
                best_fallback = (fkey, float(value))

    best_threshold = best_eligible[1] if best_eligible is not None else best_fallback[1]
    metrics = score_at_threshold(
        labels, probabilities, best_threshold, roc_auc=roc_auc, pr_auc=pr_auc, brier=brier
    )
    return best_threshold, metrics


def build_logistic_regression(c_value: float, class_weight: str | None = "balanced") -> LogisticRegression:
    return LogisticRegression(
        C=c_value,
        class_weight=class_weight,
        max_iter=1000,
        solver="liblinear",
        random_state=RANDOM_STATE,
    )


def build_calibrated_svc(c_value: float = 1.0, class_weight: str | None = None) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(
        estimator=LinearSVC(
            C=c_value,
            class_weight=class_weight,
            max_iter=3000,
            random_state=RANDOM_STATE,
        ),
        cv=3,
        method="sigmoid",
    )


def build_sgd_log(alpha: float = 3e-5) -> SGDClassifier:
    return SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=alpha,
        max_iter=1000,
        tol=1e-4,
        random_state=RANDOM_STATE,
    )


def build_complement_nb() -> ComplementNB:
    return ComplementNB(alpha=1.0)


def build_calibrated_ensemble(best_lr_unbal_c: float, best_lr_bal_c: float, best_svc_c: float) -> VotingClassifier:
    return VotingClassifier(
        estimators=[
            ("lr_unbal", build_logistic_regression(best_lr_unbal_c, class_weight=None)),
            ("lr_bal", build_logistic_regression(best_lr_bal_c, class_weight="balanced")),
            ("svc", build_calibrated_svc(best_svc_c, class_weight=None)),
        ],
        voting="soft",
    )


def build_legacy_voting_classifier(best_lr_bal_c: float, best_svc_c: float) -> VotingClassifier:
    return VotingClassifier(
        estimators=[
            ("lr", build_logistic_regression(best_lr_bal_c, class_weight="balanced")),
            ("svc", build_calibrated_svc(best_svc_c, class_weight="balanced")),
            ("nb", build_complement_nb()),
        ],
        voting="soft",
    )


def measure_inference_latency_ms(
    vectorizer: FeatureUnion,
    classifier,
    sample_texts: list[str],
) -> float:
    """Measure average end-to-end single-message inference latency (preprocess + TF-IDF + predict)."""
    subset = sample_texts[:LATENCY_SAMPLE_SIZE]
    if not subset:
        return 0.0

    for text in subset[:5]:
        cleaned = preprocess_for_ml(text)
        classifier.predict_proba(vectorizer.transform([cleaned]))

    start = time.perf_counter()
    for text in subset:
        cleaned = preprocess_for_ml(text)
        vec = vectorizer.transform([cleaned])
        classifier.predict_proba(vec)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return round(elapsed_ms / len(subset), 4)


def augment_training_split(
    texts: list[str],
    labels: np.ndarray,
    sources: list[str],
    extra_safe_texts: list[str],
) -> tuple[list[str], np.ndarray, list[str], int]:
    """Preprocess and append hard-negative safe examples to a training split without duplicates."""
    existing = set(texts)
    added: list[str] = []
    for raw in extra_safe_texts:
        cleaned = preprocess_for_ml(raw)
        if cleaned and cleaned not in existing:
            existing.add(cleaned)
            added.append(cleaned)
    if not added:
        return list(texts), labels.copy(), list(sources), 0
    augmented_texts = list(texts) + added
    augmented_labels = np.concatenate([labels, np.zeros(len(added), dtype=int)])
    augmented_sources = list(sources) + ["hard_negative"] * len(added)
    return augmented_texts, augmented_labels, augmented_sources, len(added)


def write_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def backup_live_artifacts() -> Path | None:
    """Back up existing live model artifacts before replacing them."""
    existing = [
        MODEL_DIR / name
        for name in ("model.pkl", "vectorizer.pkl", "model_metadata.json")
        if (MODEL_DIR / name).exists()
    ]
    if not existing:
        return None
    backup_dir = MODEL_DIR / "backups" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_dir.mkdir(parents=True, exist_ok=False)
    for path in existing:
        shutil.copy2(path, backup_dir / path.name)
    return backup_dir


def tune_hyperparameter(
    name: str,
    grid: tuple,
    builder,
    fit_features,
    fit_labels: np.ndarray,
    fit_weights: np.ndarray,
    val_features,
    val_labels: np.ndarray,
    max_fpr: float,
) -> tuple[float, list[dict]]:
    print(f"\nTuning {name} over {list(grid)}...")
    results: list[dict] = []
    best_val = grid[0]
    best_score = (-1.0, -1.0, -1.0)
    for param in grid:
        clf = builder(param)
        clf.fit(fit_features, fit_labels, sample_weight=fit_weights)
        val_probs = aggressive_probabilities(clf, val_features)
        thresh, val_m = choose_threshold(val_labels, val_probs, max_fpr=max_fpr)
        results.append({"param": param, **val_m})
        print(
            f"  param={str(param):<7} | thresh={thresh:.3f} | val_F1={val_m['f1']:.4f} "
            f"| val_Rec={val_m['recall']:.4f} | val_FPR={val_m['false_positive_rate']:.4f} "
            f"| val_AUC={val_m['roc_auc']:.4f} | Brier={val_m['brier_score']:.4f}"
        )
        key = (val_m["f1"], val_m["roc_auc"], -val_m["brier_score"])
        if val_m["false_positive_rate"] <= max_fpr and key > best_score:
            best_score = key
            best_val = param
    if best_score[0] < 0:
        best_val = max(results, key=lambda r: (r["f1"], r["roc_auc"]))["param"]
    print(f"Selected {name} param={best_val}")
    return best_val, results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_FILE, help="CSV with text,label[,source] columns")
    parser.add_argument("--max-fpr", type=float, default=MAX_VALIDATION_FALSE_POSITIVE_RATE)
    parser.add_argument(
        "--dataset1-weight",
        type=float,
        default=DEFAULT_DATASET1_WEIGHT,
        help="Domain sample weight applied to dataset1 (non-tweet chat domain) during training.",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Run benchmarking without overwriting live model/ artifacts.",
    )
    args = parser.parse_args()

    texts, labels, sources, class_counts = load_data(args.data)
    all_indices = np.arange(len(labels))
    train_indices, test_indices = train_test_split(
        all_indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    fit_indices, validation_indices = train_test_split(
        train_indices,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels[train_indices],
    )

    raw_fit_texts = [texts[i] for i in fit_indices]
    raw_fit_labels = labels[fit_indices]
    raw_fit_sources = [sources[i] for i in fit_indices]
    validation_texts = [texts[i] for i in validation_indices]
    validation_labels = labels[validation_indices]
    raw_train_texts = [texts[i] for i in train_indices]
    raw_train_labels = labels[train_indices]
    raw_train_sources = [sources[i] for i in train_indices]
    test_texts = [texts[i] for i in test_indices]
    test_labels = labels[test_indices]
    test_sources = [sources[i] for i in test_indices]

    fit_texts, fit_labels, fit_sources, fit_added = augment_training_split(
        raw_fit_texts, raw_fit_labels, raw_fit_sources, HARD_NEGATIVE_SAFE_EXAMPLES
    )
    full_train_texts, full_train_labels, full_train_sources, train_added = augment_training_split(
        raw_train_texts, raw_train_labels, raw_train_sources, HARD_NEGATIVE_SAFE_EXAMPLES
    )

    fit_weights = build_sample_weights(fit_sources, dataset1_weight=args.dataset1_weight)
    full_train_weights = build_sample_weights(full_train_sources, dataset1_weight=args.dataset1_weight)

    print(f"scikit-learn version: {sklearn.__version__}")
    print(f"Dataset: {args.data} | {len(texts):,} unique, non-conflicting examples; labels={class_counts}")
    print(
        f"Domain sample weights: dataset1={args.dataset1_weight:.2f}, "
        "dataset2=1.00, dataset4=1.00, hard_negative=1.00"
    )
    print(
        f"Split: fit={len(fit_texts):,} (+{fit_added} hard-negatives), "
        f"validation={len(validation_texts):,}, "
        f"test={len(test_texts):,}"
    )

    print("\nFitting TF-IDF FeatureUnion (word 1-3 + char_wb 3-5) on preprocess_for_ml() text...")
    val_vectorizer = make_vectorizer()
    fit_features = val_vectorizer.fit_transform(fit_texts)
    val_features = val_vectorizer.transform(validation_texts)

    final_vectorizer = make_vectorizer()
    full_train_features = final_vectorizer.fit_transform(full_train_texts)
    test_features = final_vectorizer.transform(test_texts)
    print(f"Feature count: {full_train_features.shape[1]:,}")

    best_lr_unbal_c, lr_unbal_tuning = tune_hyperparameter(
        "LogisticRegression(unbalanced)",
        LOGISTIC_C_GRID,
        lambda c: build_logistic_regression(c, class_weight=None),
        fit_features,
        fit_labels,
        fit_weights,
        val_features,
        validation_labels,
        args.max_fpr,
    )
    best_lr_bal_c, lr_bal_tuning = tune_hyperparameter(
        "LogisticRegression(balanced)",
        LOGISTIC_C_GRID,
        lambda c: build_logistic_regression(c, class_weight="balanced"),
        fit_features,
        fit_labels,
        fit_weights,
        val_features,
        validation_labels,
        args.max_fpr,
    )
    best_svc_c, svc_tuning = tune_hyperparameter(
        "CalibratedLinearSVC",
        SVC_C_GRID,
        lambda c: build_calibrated_svc(c, class_weight=None),
        fit_features,
        fit_labels,
        fit_weights,
        val_features,
        validation_labels,
        args.max_fpr,
    )
    best_sgd_alpha, sgd_tuning = tune_hyperparameter(
        "SGDClassifier(log_loss)",
        SGD_ALPHA_GRID,
        lambda a: build_sgd_log(a),
        fit_features,
        fit_labels,
        fit_weights,
        val_features,
        validation_labels,
        args.max_fpr,
    )

    model_specs = [
        ("complement_nb", "ComplementNB", build_complement_nb),
        (
            "logistic_regression_unbal",
            f"LogisticRegression(C={best_lr_unbal_c},unbal)",
            lambda: build_logistic_regression(best_lr_unbal_c, class_weight=None),
        ),
        (
            "logistic_regression_bal",
            f"LogisticRegression(C={best_lr_bal_c},bal)",
            lambda: build_logistic_regression(best_lr_bal_c, class_weight="balanced"),
        ),
        (
            "calibrated_linear_svc",
            f"CalibratedLinearSVC(C={best_svc_c})",
            lambda: build_calibrated_svc(best_svc_c, class_weight=None),
        ),
        (
            "sgd_log_loss",
            f"SGDLogLoss(a={best_sgd_alpha})",
            lambda: build_sgd_log(best_sgd_alpha),
        ),
        (
            "calibrated_ensemble",
            "SoftVote(LRu+LRb+SVC)",
            lambda: build_calibrated_ensemble(best_lr_unbal_c, best_lr_bal_c, best_svc_c),
        ),
        (
            "voting_ensemble",
            "VotingClassifier(LR+SVC+NB)",
            lambda: build_legacy_voting_classifier(best_lr_bal_c, best_svc_c),
        ),
    ]

    benchmark_results = []
    fitted_final_models = {}
    test_probabilities_map = {}

    print("\nBenchmarking 7 classifiers on held-out test set...")
    for model_key, display_name, factory in model_specs:
        t0 = time.perf_counter()
        val_clf = factory()
        val_clf.fit(fit_features, fit_labels, sample_weight=fit_weights)
        val_probs = aggressive_probabilities(val_clf, val_features)
        calibrated_threshold, val_metrics = choose_threshold(
            validation_labels, val_probs, max_fpr=args.max_fpr
        )

        final_clf = factory()
        final_clf.fit(full_train_features, full_train_labels, sample_weight=full_train_weights)
        train_time_s = round(time.perf_counter() - t0, 2)

        test_probs = aggressive_probabilities(final_clf, test_features)
        test_metrics = score_at_threshold(test_labels, test_probs, calibrated_threshold)
        latency_ms = measure_inference_latency_ms(final_vectorizer, final_clf, test_texts)

        fitted_final_models[model_key] = final_clf
        test_probabilities_map[model_key] = test_probs

        record = {
            "model_key": model_key,
            "model_name": display_name,
            "threshold": round(calibrated_threshold, 4),
            "validation_metrics": val_metrics,
            **test_metrics,
            "avg_inference_latency_ms": latency_ms,
            "train_time_seconds": train_time_s,
            "is_selected": False,
        }
        benchmark_results.append(record)
        print(
            f"  {display_name:<30} | thr={calibrated_threshold:.3f} "
            f"| Acc={test_metrics['accuracy']:.4f} | Prec={test_metrics['precision']:.4f} "
            f"| Rec={test_metrics['recall']:.4f} | F1={test_metrics['f1']:.4f} "
            f"| AUC={test_metrics['roc_auc']:.4f} | PR={test_metrics['pr_auc']:.4f} "
            f"| Brier={test_metrics['brier_score']:.4f} | FPR={test_metrics['false_positive_rate']:.4f} "
            f"| Lat={latency_ms:.3f}ms"
        )

    eligible_models = [
        r for r in benchmark_results
        if r["validation_metrics"]["false_positive_rate"] <= args.max_fpr
    ]
    pool = eligible_models if eligible_models else benchmark_results
    winner = max(
        pool,
        key=lambda r: (
            r["validation_metrics"]["f1"],
            r["validation_metrics"]["recall"],
            r["validation_metrics"]["roc_auc"],
            -r["validation_metrics"]["brier_score"],
        ),
    )
    winner["is_selected"] = True
    winning_key = winner["model_key"]
    winning_clf = fitted_final_models[winning_key]
    winning_test_probs = test_probabilities_map[winning_key]
    per_source_metrics = score_by_source(
        test_labels, winning_test_probs, test_sources, winner["threshold"]
    )

    print(
        f"\nSelected best model: {winner['model_name']} "
        f"(threshold={winner['threshold']:.4f}, test Acc={winner['accuracy']:.4f}, "
        f"F1={winner['f1']:.4f}, Recall={winner['recall']:.4f}, "
        f"AUC={winner['roc_auc']:.4f}, PR-AUC={winner['pr_auc']:.4f}, "
        f"FPR={winner['false_positive_rate']:.4f})"
    )
    print("\nWinning model held-out metrics by dataset source:")
    for src, sm in per_source_metrics.items():
        print(
            f"  {src:<10} (n={sm['count']:>5}, safe={sm['safe_count']:>4}, aggr={sm['aggressive_count']:>5}) "
            f"| Acc={sm['accuracy']:.4f} | Prec={sm['precision']:.4f} | Rec={sm['recall']:.4f} "
            f"| F1={sm['f1']:.4f} | AUC={sm['roc_auc']:.4f} | FPR={sm['false_positive_rate']:.4f}"
        )

    if args.no_export:
        print("\nSkipping live model export (--no-export specified).")
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    backup_dir = backup_live_artifacts()
    if backup_dir:
        print(f"\nBacked up previous live artifacts to {backup_dir}")

    joblib.dump(winning_clf, MODEL_DIR / "model.pkl", compress=3)
    joblib.dump(final_vectorizer, MODEL_DIR / "vectorizer.pkl", compress=3)

    np.savez_compressed(
        MODEL_DIR / "benchmark_curves.npz",
        test_labels=test_labels,
        **{f"probs_{k}": v for k, v in test_probabilities_map.items()},
    )

    try:
        dataset_name = args.data.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        dataset_name = args.data.resolve().as_posix()

    metadata = {
        "model_key": winning_key,
        "model_name": winner["model_name"],
        "sklearn_version": sklearn.__version__,
        "preprocessing": "text_preprocessing.preprocess_for_ml",
        "dataset": dataset_name,
        "dataset_size": len(texts),
        "class_counts": class_counts,
        "domain_sample_weights": {
            "dataset1": float(args.dataset1_weight),
            "dataset2": 1.0,
            "dataset4": 1.0,
            "hard_negative": 1.0,
        },
        "hard_negative_examples_added": train_added,
        "train_size": len(full_train_texts),
        "validation_size": len(validation_texts),
        "test_size": len(test_texts),
        "random_state": RANDOM_STATE,
        "training_date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "threshold": winner["threshold"],
        "threshold_selection": (
            "maximum validation recall with safe-message false-positive rate <= "
            f"{args.max_fpr:.2f}"
        ),
        "selected_hyperparameters": {
            "lr_unbalanced_c": best_lr_unbal_c,
            "lr_balanced_c": best_lr_bal_c,
            "calibrated_svc_c": best_svc_c,
            "sgd_alpha": best_sgd_alpha,
        },
        "logistic_c_tuning": lr_bal_tuning,
        "logistic_unbalanced_c_tuning": lr_unbal_tuning,
        "svc_c_tuning": svc_tuning,
        "sgd_alpha_tuning": sgd_tuning,
        "validation_metrics": winner["validation_metrics"],
        "test_metrics": {
            "threshold": winner["threshold"],
            "accuracy": winner["accuracy"],
            "precision": winner["precision"],
            "recall": winner["recall"],
            "f1": winner["f1"],
            "roc_auc": winner["roc_auc"],
            "pr_auc": winner["pr_auc"],
            "brier_score": winner["brier_score"],
            "false_positive_rate": winner["false_positive_rate"],
            "confusion_matrix": winner["confusion_matrix"],
        },
        "test_metrics_by_source": per_source_metrics,
        "avg_inference_latency_ms": winner["avg_inference_latency_ms"],
        "feature_count": int(full_train_features.shape[1]),
        "labels": {"0": "SAFE", "1": "AGGRESSIVE"},
    }
    write_json(MODEL_DIR / "model_metadata.json", metadata)

    benchmark_payload = {
        "generated_at": metadata["training_date"],
        "sklearn_version": sklearn.__version__,
        "preprocessing": "text_preprocessing.preprocess_for_ml",
        "dataset": dataset_name,
        "domain_sample_weights": metadata["domain_sample_weights"],
        "test_size": len(test_texts),
        "max_validation_fpr": args.max_fpr,
        "selected_model_key": winning_key,
        "selected_model_name": winner["model_name"],
        "selected_hyperparameters": metadata["selected_hyperparameters"],
        "models": benchmark_results,
        "selected_test_metrics_by_source": per_source_metrics,
    }
    write_json(MODEL_DIR / "benchmark_results.json", benchmark_payload)
    print(f"Exported live artifacts to {MODEL_DIR}")


if __name__ == "__main__":
    main()
