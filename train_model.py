"""Train, benchmark, calibrate, and export the CyberGuard ML classifier.

Benchmarks ComplementNB, tuned LogisticRegression, Calibrated LinearSVC, and a
soft VotingClassifier on a shared stratified train/validation/test split using a
word (1-3) + char_wb (3-5) TF-IDF FeatureUnion. The final held-out test split is
kept strictly out of fitting, hard-negative augmentation, and threshold tuning.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "datasets" / "cleaned_dataset.csv"
MODEL_DIR = ROOT / "model"
MAX_VALIDATION_FALSE_POSITIVE_RATE = 0.04
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20
RANDOM_STATE = 42
LOGISTIC_C_GRID = (0.5, 1.0, 2.0, 5.0)
LATENCY_SAMPLE_SIZE = 300

# Clean conversational & hard-negative safe examples added ONLY to the training
# partition so the classifier learns safe academic, tech, and idiomatic contexts.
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
    "Don't tell her to shut up; let her finish explaining her idea.",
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
    "The word idiot appears in standard English dictionaries.",
    "He told me 'fuck you' in the lobby, so I reported it and walked away.",
    "Have a safe trip home and text me once you arrive.",
]


def load_data(path: Path) -> tuple[list[str], np.ndarray, dict[str, int]]:
    """Load and deduplicate the binary cyber-aggression dataset."""
    frame = pd.read_csv(path)
    if not {"text", "label"}.issubset(frame.columns):
        raise ValueError("Dataset must contain 'text' and 'label' columns.")

    frame = frame.dropna(subset=["text", "label"]).copy()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = pd.to_numeric(frame["label"], errors="coerce")
    frame = frame[(frame["text"] != "") & frame["label"].isin([0, 1])].copy()
    frame["label"] = frame["label"].astype(int)

    # Collapse case and whitespace duplicates; drop conflicting labels.
    frame["_key"] = frame["text"].str.lower().str.replace(r"\s+", " ", regex=True)
    label_counts = frame.groupby("_key")["label"].nunique()
    conflicting = set(label_counts[label_counts > 1].index)
    frame = frame[~frame["_key"].isin(conflicting)]
    frame = frame.drop_duplicates("_key", keep="first")

    if frame["label"].nunique() != 2:
        raise ValueError("Training requires both safe (0) and aggressive (1) examples.")

    counts = {str(key): int(value) for key, value in frame["label"].value_counts().sort_index().items()}
    return frame["text"].tolist(), frame["label"].to_numpy(dtype=int), counts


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


def aggressive_probabilities(classifier, features) -> np.ndarray:
    """Extract class-1 (aggressive) probabilities from a fitted classifier."""
    probs = classifier.predict_proba(features)
    classes = list(getattr(classifier, "classes_", [0, 1]))
    index = next(
        (i for i, val in enumerate(classes) if str(val).strip().upper() in {"1", "AGGRESSIVE"}),
        min(1, probs.shape[1] - 1),
    )
    return np.asarray(probs[:, index], dtype=float)


def score_at_threshold(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    """Compute binary classification metrics and ROC-AUC at a given threshold."""
    predicted = probabilities >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, average="binary", pos_label=1, zero_division=0
    )
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    true_negative, false_positive, _, _ = matrix.ravel()
    roc_auc = roc_auc_score(labels, probabilities)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(labels, predicted)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "false_positive_rate": round(float(false_positive / max(1, true_negative + false_positive)), 4),
        "confusion_matrix": matrix.tolist(),
    }


def choose_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    max_fpr: float = MAX_VALIDATION_FALSE_POSITIVE_RATE,
) -> tuple[float, dict]:
    """Select the probability threshold maximizing Recall while keeping FPR <= max_fpr."""
    candidates = np.arange(0.05, 0.991, 0.005)
    scored = [(float(value), score_at_threshold(labels, probabilities, value)) for value in candidates]
    eligible = [item for item in scored if item[1]["false_positive_rate"] <= max_fpr]
    if eligible:
        threshold, metrics = max(
            eligible,
            key=lambda item: (item[1]["recall"], item[1]["f1"], -item[1]["false_positive_rate"]),
        )
    else:
        threshold, metrics = max(
            scored,
            key=lambda item: (-item[1]["false_positive_rate"], item[1]["f1"]),
        )
    return threshold, metrics


def build_logistic_regression(c_value: float) -> LogisticRegression:
    return LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=1000,
        solver="liblinear",
        random_state=RANDOM_STATE,
    )


def build_calibrated_svc() -> CalibratedClassifierCV:
    return CalibratedClassifierCV(
        estimator=LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=3000,
            random_state=RANDOM_STATE,
        ),
        cv=3,
        method="sigmoid",
    )


def build_complement_nb() -> ComplementNB:
    return ComplementNB(alpha=1.0)


def build_voting_classifier(best_c: float) -> VotingClassifier:
    return VotingClassifier(
        estimators=[
            ("lr", build_logistic_regression(best_c)),
            ("svc", build_calibrated_svc()),
            ("nb", build_complement_nb()),
        ],
        voting="soft",
    )


def measure_inference_latency_ms(
    vectorizer: FeatureUnion,
    classifier,
    sample_texts: list[str],
) -> float:
    """Measure average end-to-end single-message inference latency in milliseconds."""
    subset = sample_texts[:LATENCY_SAMPLE_SIZE]
    if not subset:
        return 0.0

    # Warm up caches before timing
    for text in subset[:5]:
        classifier.predict_proba(vectorizer.transform([text]))

    start = time.perf_counter()
    for text in subset:
        vec = vectorizer.transform([text])
        classifier.predict_proba(vec)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return round(elapsed_ms / len(subset), 4)


def augment_training_split(
    texts: list[str],
    labels: np.ndarray,
    extra_safe_texts: list[str],
) -> tuple[list[str], np.ndarray, int]:
    """Append hard-negative safe examples to a training split without duplicates."""
    existing = {t.strip().lower() for t in texts}
    added = [t for t in extra_safe_texts if t.strip().lower() not in existing]
    if not added:
        return list(texts), labels.copy(), 0
    augmented_texts = list(texts) + added
    augmented_labels = np.concatenate([labels, np.zeros(len(added), dtype=int)])
    return augmented_texts, augmented_labels, len(added)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_FILE, help="CSV with text,label columns")
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Run benchmarking without overwriting live model/ artifacts.",
    )
    args = parser.parse_args()

    texts, labels, class_counts = load_data(args.data)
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
    validation_texts = [texts[i] for i in validation_indices]
    validation_labels = labels[validation_indices]
    raw_train_texts = [texts[i] for i in train_indices]
    raw_train_labels = labels[train_indices]
    test_texts = [texts[i] for i in test_indices]
    test_labels = labels[test_indices]

    # Augment only fit and full-train partitions with hard-negative safe examples.
    fit_texts, fit_labels, fit_added = augment_training_split(
        raw_fit_texts, raw_fit_labels, HARD_NEGATIVE_SAFE_EXAMPLES
    )
    full_train_texts, full_train_labels, train_added = augment_training_split(
        raw_train_texts, raw_train_labels, HARD_NEGATIVE_SAFE_EXAMPLES
    )

    print(f"scikit-learn version: {sklearn.__version__}")
    print(f"Dataset: {len(texts):,} unique, non-conflicting examples; labels={class_counts}")
    print(
        f"Split: fit={len(fit_texts):,} (+{fit_added} hard-negatives), "
        f"validation={len(validation_texts):,}, "
        f"test={len(test_texts):,}"
    )

    # Fit shared FeatureUnions for validation tuning and final training.
    print("\nFitting TF-IDF FeatureUnion (word 1-3 + char_wb 3-5)...")
    val_vectorizer = make_vectorizer()
    fit_features = val_vectorizer.fit_transform(fit_texts)
    val_features = val_vectorizer.transform(validation_texts)

    final_vectorizer = make_vectorizer()
    full_train_features = final_vectorizer.fit_transform(full_train_texts)
    test_features = final_vectorizer.transform(test_texts)
    print(f"Feature count: {full_train_features.shape[1]:,}")

    # Tune LogisticRegression C on validation split.
    print(f"\nTuning LogisticRegression C over {list(LOGISTIC_C_GRID)}...")
    c_tuning_results = []
    best_c = LOGISTIC_C_GRID[0]
    best_c_score = (-1.0, -1.0)
    for c_val in LOGISTIC_C_GRID:
        lr_candidate = build_logistic_regression(c_val)
        lr_candidate.fit(fit_features, fit_labels)
        val_probs = aggressive_probabilities(lr_candidate, val_features)
        thresh, val_m = choose_threshold(validation_labels, val_probs)
        c_tuning_results.append({"C": c_val, "threshold": round(thresh, 4), **val_m})
        print(
            f"  C={c_val:<4} | thresh={thresh:.3f} | val_F1={val_m['f1']:.4f} "
            f"| val_Recall={val_m['recall']:.4f} | val_FPR={val_m['false_positive_rate']:.4f} "
            f"| val_AUC={val_m['roc_auc']:.4f}"
        )
        key = (val_m["f1"], val_m["roc_auc"])
        if val_m["false_positive_rate"] <= MAX_VALIDATION_FALSE_POSITIVE_RATE and key > best_c_score:
            best_c_score = key
            best_c = c_val
    if best_c_score[0] < 0:
        best_c = max(c_tuning_results, key=lambda r: r["f1"])["C"]
    print(f"Selected LogisticRegression C={best_c}")

    # Benchmark all 4 models on the exact same splits.
    model_specs = [
        ("complement_nb", "ComplementNB", build_complement_nb),
        ("logistic_regression", f"LogisticRegression(C={best_c})", lambda: build_logistic_regression(best_c)),
        ("calibrated_linear_svc", "CalibratedLinearSVC", build_calibrated_svc),
        ("voting_ensemble", "VotingClassifier(LR+SVC+NB)", lambda: build_voting_classifier(best_c)),
    ]

    benchmark_results = []
    fitted_final_models = {}
    test_probabilities_map = {}

    print("\nBenchmarking 4 classifiers on held-out test set...")
    for model_key, display_name, factory in model_specs:
        t0 = time.perf_counter()
        val_clf = factory()
        val_clf.fit(fit_features, fit_labels)
        val_probs = aggressive_probabilities(val_clf, val_features)
        calibrated_threshold, val_metrics = choose_threshold(validation_labels, val_probs)

        final_clf = factory()
        final_clf.fit(full_train_features, full_train_labels)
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
            f"  {display_name:<28} | thresh={calibrated_threshold:.3f} "
            f"| Acc={test_metrics['accuracy']:.4f} | Prec={test_metrics['precision']:.4f} "
            f"| Rec={test_metrics['recall']:.4f} | F1={test_metrics['f1']:.4f} "
            f"| AUC={test_metrics['roc_auc']:.4f} | FPR={test_metrics['false_positive_rate']:.4f} "
            f"| Lat={latency_ms:.3f}ms"
        )

    # Select winning model: highest validation F1 / Recall respecting FPR <= 0.04 (tie-break: ROC-AUC)
    eligible_models = [
        r for r in benchmark_results
        if r["validation_metrics"]["false_positive_rate"] <= MAX_VALIDATION_FALSE_POSITIVE_RATE
    ]
    pool = eligible_models if eligible_models else benchmark_results
    winner = max(
        pool,
        key=lambda r: (
            r["validation_metrics"]["f1"],
            r["validation_metrics"]["recall"],
            r["validation_metrics"]["roc_auc"],
        ),
    )
    winner["is_selected"] = True
    winning_key = winner["model_key"]
    winning_clf = fitted_final_models[winning_key]
    print(
        f"\nSelected best model: {winner['model_name']} "
        f"(threshold={winner['threshold']:.4f}, test F1={winner['f1']:.4f}, "
        f"test Recall={winner['recall']:.4f}, test FPR={winner['false_positive_rate']:.4f})"
    )

    if args.no_export:
        print("Skipping live model export (--no-export specified).")
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    backup_dir = backup_live_artifacts()
    if backup_dir:
        print(f"Backed up previous live artifacts to {backup_dir}")

    joblib.dump(winning_clf, MODEL_DIR / "model.pkl", compress=3)
    joblib.dump(final_vectorizer, MODEL_DIR / "vectorizer.pkl", compress=3)

    # Save lightweight test-set probability cache for fast plotting in evaluate_model.py
    np.savez_compressed(
        MODEL_DIR / "benchmark_curves.npz",
        test_labels=test_labels,
        **{f"probs_{k}": v for k, v in test_probabilities_map.items()},
    )

    try:
        dataset_name = str(args.data.resolve().relative_to(ROOT))
    except ValueError:
        dataset_name = str(args.data.resolve())

    metadata = {
        "model_key": winning_key,
        "model_name": winner["model_name"],
        "sklearn_version": sklearn.__version__,
        "dataset": dataset_name,
        "dataset_size": len(texts),
        "class_counts": class_counts,
        "hard_negative_examples_added": train_added,
        "train_size": len(full_train_texts),
        "validation_size": len(validation_texts),
        "test_size": len(test_texts),
        "random_state": RANDOM_STATE,
        "training_date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "threshold": winner["threshold"],
        "threshold_selection": (
            "maximum validation recall with safe-message false-positive rate <= "
            f"{MAX_VALIDATION_FALSE_POSITIVE_RATE:.2f}"
        ),
        "logistic_c_tuning": c_tuning_results,
        "selected_logistic_c": best_c,
        "validation_metrics": winner["validation_metrics"],
        "test_metrics": {
            "threshold": winner["threshold"],
            "accuracy": winner["accuracy"],
            "precision": winner["precision"],
            "recall": winner["recall"],
            "f1": winner["f1"],
            "roc_auc": winner["roc_auc"],
            "false_positive_rate": winner["false_positive_rate"],
            "confusion_matrix": winner["confusion_matrix"],
        },
        "avg_inference_latency_ms": winner["avg_inference_latency_ms"],
        "feature_count": int(full_train_features.shape[1]),
        "labels": {"0": "SAFE", "1": "AGGRESSIVE"},
    }
    write_json(MODEL_DIR / "model_metadata.json", metadata)

    benchmark_payload = {
        "generated_at": metadata["training_date"],
        "sklearn_version": sklearn.__version__,
        "dataset": dataset_name,
        "test_size": len(test_texts),
        "max_validation_fpr": MAX_VALIDATION_FALSE_POSITIVE_RATE,
        "selected_model_key": winning_key,
        "selected_model_name": winner["model_name"],
        "logistic_c_tuning": c_tuning_results,
        "models": benchmark_results,
    }
    write_json(MODEL_DIR / "benchmark_results.json", benchmark_payload)
    print(f"Exported live artifacts to {MODEL_DIR}")


if __name__ == "__main__":
    main()
