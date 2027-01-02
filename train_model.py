"""Train, benchmark, calibrate, and export CyberGuard AI's real-time classifiers.

Key efficiency & accuracy upgrades:
  - Uses shared `text_preprocessing.preprocess_for_ml` (including emoji tokens)
    identically across dataset prep, training, evaluation, and live inference.
  - Combines word n-grams (binary presence or TF-IDF) and character TF-IDF.
  - Applies domain + short-message sample weighting (dataset1=2.0, <=8 words=1.5)
    so short real-time chat messages and non-tweet examples are not drowned out.
  - Reports 5-fold Stratified CV stability, ECE (Expected Calibration Error),
    Brier score, PR-AUC, per-source slices, and message-length slices.
  - Exports a calibrated warn_threshold alongside the hard-block threshold for
    3-tier ALLOW / WARN / BLOCK real-time moderation.
  - Trains a lightweight secondary multi-class subtype classifier
    (`model/category_model.pkl`) sharing the exact same vectorizer so blocked/warned
    messages get granular categories at near-zero extra latency.

The held-out test split is kept strictly out of fitting, hard-negative
augmentation, hyperparameter tuning, CV, and threshold selection.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import Counter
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
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from subtype_detector import SubtypeDetector
from text_preprocessing import preprocess_for_ml


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "datasets" / "cleaned_dataset.csv"
MODEL_DIR = ROOT / "model"
MAX_VALIDATION_FALSE_POSITIVE_RATE = 0.04
MAX_WARN_VALIDATION_FPR = 0.10
DEFAULT_DATASET1_WEIGHT = 2.0
DEFAULT_SHORT_MSG_WEIGHT = 1.5
SHORT_MSG_MAX_WORDS = 8
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20
RANDOM_STATE = 42
LOGISTIC_C_GRID = (0.5, 1.0, 2.0, 4.0)
SVC_C_GRID = (0.5, 1.0, 2.0, 4.0)
SGD_ALPHA_GRID = (1e-5, 3e-5, 1e-4)
LATENCY_SAMPLE_SIZE = 300
MIN_SUBTYPE_SAMPLES = 50

# Clean conversational & hard-negative safe examples added ONLY to the training
# partition. The separate routing smoke tests may reuse these phrases.
HARD_NEGATIVE_SAFE_EXAMPLES = [
    # Academic / school contexts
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
    # Software / engineering contexts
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

# Paraphrased indirect harassment, competence insults, sarcasm, and code-mixed
# Indian-English/Hinglish/Tenglish abuse added ONLY to the training split.
# Zero verbatim overlap with any test/QA probe.
HARD_POSITIVE_ABUSE_EXAMPLES = [
    # Indirect harassment / exclusion / competence insults
    "You are seriously the most incompetent partner in this squad.",
    "Quit playing and uninstall your account already.",
    "Keep your worthless commentary to yourself, nobody cares.",
    "Whine about it elsewhere, we are tired of listening to you.",
    "Quit draining everybody's energy with your nonsense.",
    "Please leave the lobby, you drag the whole team down.",
    "You contribute nothing useful to this conversation.",
    "Nobody invited your clueless take here.",
    "Everything gets worse whenever you join the voice channel.",
    "Save your pathetic excuses for someone who actually respects you.",
    "You are an embarrassment to everyone working on this project.",
    "Stop pretending you know anything, you are completely clueless.",
    # Sarcastic / passive-aggressive attacks
    "Amazing job ruining the entire demo in record time.",
    "Congratulations, that might be the worst mistake anyone has made all year.",
    "Brilliant work breaking everything you touch as usual.",
    "Truly remarkable how you manage to fail even the simplest task.",
    "Oh great, another disaster courtesy of your genius brain.",
    "Incredible effort turning a five-minute fix into a total failure.",
    # Indian-English / Hinglish / Tenglish abuse
    "Stop acting like a total fool and use your head.",
    "Is your skull completely hollow or are you just pretending?",
    "You are a complete waste fellow with zero sense.",
    "Keep quiet and stop talking nonsense right now.",
    "Are you crazy, stop messing with my head.",
    "You good-for-nothing person, you cannot do one job right.",
    "What a first-rate donkey you are behaving like.",
    "You are such a useless fellow in every group project.",
    "Stop blabbering rubbish and sit silently.",
    "Nuvvu pedda waste gadu ra, buddi ledu.",
    "Burra takkuva vedhava laaga behave cheyyaku.",
    "Noru mooskoni kurcho, chetha matalu aapu.",
    "Bilkul bewakoof aur nikamma insaan hai tu.",
    "Bakwas band karo aur chup chap baitho.",
    "Dimag se paidal hai kya tu?",
    "Tujhse kuch nahi hoga bekaar aadmi.",
]


def load_data_frame(path: Path) -> pd.DataFrame:
    """Retain original text beside the training key so evaluation can replay raw input."""
    frame = pd.read_csv(path)
    if not {"text", "label"}.issubset(frame.columns):
        raise ValueError("Dataset must contain 'text' and 'label' columns.")

    frame = frame.dropna(subset=["text", "label"]).copy()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = pd.to_numeric(frame["label"], errors="coerce")
    frame = frame[(frame["text"] != "") & frame["label"].isin([0, 1])].copy()
    frame["label"] = frame["label"].astype(int)
    frame["source"] = frame["source"].fillna("unknown").astype(str) if "source" in frame.columns else "unknown"
    frame["subtype"] = frame["subtype"].fillna("aggressive").astype(str) if "subtype" in frame.columns else "aggressive"

    frame["_key"] = frame["text"].map(preprocess_for_ml)
    frame = frame[frame["_key"].str.len() >= 2].copy()

    label_counts = frame.groupby("_key")["label"].nunique()
    conflicting = set(label_counts[label_counts > 1].index)
    frame = frame[~frame["_key"].isin(conflicting)]
    frame = frame.drop_duplicates("_key", keep="first")

    if frame["label"].nunique() != 2:
        raise ValueError("Training requires both safe (0) and aggressive (1) examples.")

    return frame.reset_index(drop=True)


def load_data(
    path: Path,
) -> tuple[list[str], np.ndarray, list[str], list[str], dict[str, int]]:
    return training_arrays(load_data_frame(path))


def training_arrays(frame: pd.DataFrame):
    counts = {str(k): int(v) for k, v in frame["label"].value_counts().sort_index().items()}
    return (
        frame["_key"].tolist(),
        frame["label"].to_numpy(dtype=int),
        frame["source"].tolist(),
        frame["subtype"].tolist(),
        counts,
    )


def make_vectorizer(
    word_ngram_range: tuple[int, int] = (1, 2),
    char_ngram_range: tuple[int, int] = (3, 5),
    min_df: int = 3,
    max_df: float = 0.98,
    binary_words: bool = False,
) -> FeatureUnion:
    """Keep character TF-IDF normalized. Binary words vote once even in long texts."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=word_ngram_range,
                    min_df=min_df,
                    max_features=100_000,
                    binary=binary_words,
                    use_idf=not binary_words,
                    norm=None if binary_words else "l2",
                    sublinear_tf=not binary_words,
                    strip_accents="unicode",
                    max_df=max_df,
                    dtype=np.float32,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=char_ngram_range,
                    min_df=min_df,
                    max_features=120_000,
                    sublinear_tf=True,
                    max_df=max_df,
                    dtype=np.float32,
                ),
            ),
        ],
        transformer_weights={"word": 0.25 if binary_words else 1.0, "char": 1.0},
        n_jobs=1,
    )


def build_sample_weights(
    texts: list[str],
    sources: list[str],
    dataset1_weight: float = DEFAULT_DATASET1_WEIGHT,
    short_msg_weight: float = DEFAULT_SHORT_MSG_WEIGHT,
    short_max_words: int = SHORT_MSG_MAX_WORDS,
) -> np.ndarray:
    """Combine domain weighting (dataset1) and short-message weighting (<=8 words)."""
    weights = np.ones(len(sources), dtype=float)
    for idx, (text, src) in enumerate(zip(texts, sources)):
        w = float(dataset1_weight) if src == "dataset1" else 1.0
        if len(text.split()) <= short_max_words:
            w *= float(short_msg_weight)
        weights[idx] = w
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


def compute_ece(labels: np.ndarray, probabilities: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (lower is better calibrated)."""
    probs = np.clip(probabilities, 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(labels))
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if mask.any():
            ece += (float(mask.sum()) / n) * abs(float(labels[mask].mean()) - float(probs[mask].mean()))
    return round(float(ece), 4)


def score_at_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    roc_auc: float | None = None,
    pr_auc: float | None = None,
    brier: float | None = None,
    ece: float | None = None,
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
    if ece is None:
        ece = compute_ece(labels, probabilities)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(labels, predicted)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "brier_score": round(float(brier), 4),
        "ece": round(float(ece), 4),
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
    src_arr = np.asarray(sources)
    for src in sorted(set(sources)):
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


def score_by_length(
    labels: np.ndarray,
    probabilities: np.ndarray,
    texts: list[str],
    threshold: float,
) -> dict[str, dict]:
    """Compute held-out test metrics sliced by message word count."""
    word_counts = np.array([len(t.split()) for t in texts])
    buckets = [
        ("1_3_words", 0, 3),
        ("4_8_words", 4, 8),
        ("9_15_words", 9, 15),
        ("16plus_words", 16, 10_000),
    ]
    out: dict[str, dict] = {}
    for name, lo, hi in buckets:
        mask = (word_counts >= lo) & (word_counts <= hi)
        if not mask.any():
            continue
        metrics = score_at_threshold(labels[mask], probabilities[mask], threshold)
        metrics["count"] = int(mask.sum())
        metrics["safe_count"] = int((labels[mask] == 0).sum())
        metrics["aggressive_count"] = int((labels[mask] == 1).sum())
        out[name] = metrics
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
    ece = compute_ece(labels, probabilities)

    candidates = np.round(np.arange(0.05, 0.991, 0.005), 4)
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
        labels, probabilities, best_threshold, roc_auc=roc_auc, pr_auc=pr_auc, brier=brier, ece=ece
    )
    return best_threshold, metrics


def choose_warn_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    block_threshold: float,
    max_warn_fpr: float = MAX_WARN_VALIDATION_FPR,
) -> tuple[float, dict]:
    """Select a lower soft-warning threshold below block_threshold for 3-tier UX."""
    upper = block_threshold - 0.05
    candidates = np.round(np.arange(0.05, upper + 1e-6, 0.005), 4)
    y_pos = labels == 1
    y_neg = ~y_pos
    n_pos = int(y_pos.sum())
    n_neg = int(y_neg.sum())

    best: tuple[tuple[float, float, float], float] | None = None
    for value in candidates:
        pred = probabilities >= value
        tp = int((pred & y_pos).sum())
        fp = int((pred & y_neg).sum())
        fn = n_pos - tp
        fpr = fp / max(1, n_neg)
        rec = tp / max(1, n_pos)
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        if fpr <= max_warn_fpr:
            key = (rec, f1, -fpr)
            if best is None or key > best[0]:
                best = (key, float(value))

    # If no candidate meets the budget with a 0.05 gap, use the highest
    # grid point below the block threshold to minimize additional warnings.
    warn_t = best[1] if best is not None else block_threshold - 0.005
    return round(float(warn_t), 4), score_at_threshold(labels, probabilities, warn_t)


def calibrate_runtime(raw_texts, labels, probabilities, max_fpr, max_warn_fpr):
    """Use the same false-positive budgets for the entire policy, including forced blocks."""
    from detection_engine import runtime_validation_score

    scores = np.array([
        runtime_validation_score(text, float(probability))
        for text, probability in zip(raw_texts, probabilities, strict=True)
    ])
    block, metrics = choose_threshold(labels, scores, max_fpr)
    warn, warn_metrics = choose_warn_threshold(labels, scores, block, max_warn_fpr)
    # Forced blocks and exemptions are routing decisions, not calibrated probabilities.
    keys = ("accuracy", "precision", "recall", "f1", "false_positive_rate", "confusion_matrix")
    return {
        "runtime_threshold": round(block, 4),
        "runtime_warn_threshold": warn,
        "runtime_validation_metrics": {k: metrics[k] for k in keys},
        "runtime_warn_validation_metrics": {k: warn_metrics[k] for k in keys},
    }


def build_logistic_regression(c_value: float, class_weight: str | None = "balanced") -> LogisticRegression:
    return LogisticRegression(
        C=c_value,
        class_weight=class_weight,
        max_iter=1000,
        solver="liblinear",
        random_state=RANDOM_STATE,
    )


def build_calibrated_lr(c_value: float = 2.0, class_weight: str | None = "balanced") -> CalibratedClassifierCV:
    return CalibratedClassifierCV(
        estimator=build_logistic_regression(c_value, class_weight=class_weight),
        cv=3,
        method="sigmoid",
    )


def build_calibrated_svc(c_value: float = 0.5, class_weight: str | None = None) -> CalibratedClassifierCV:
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


def build_sgd_log(alpha: float = 1e-5) -> SGDClassifier:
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
            ("lr_bal_cal", build_calibrated_lr(best_lr_bal_c, class_weight="balanced")),
            ("svc", build_calibrated_svc(best_svc_c, class_weight=None)),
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
    extra_aggressive_texts: list[str] | None = None,
) -> tuple[list[str], np.ndarray, list[str], int, int]:
    """Preprocess and append hard-negative safe and hard-positive abuse examples."""
    existing = set(texts)
    added_safe: list[str] = []
    for raw in extra_safe_texts:
        cleaned = preprocess_for_ml(raw)
        if cleaned and cleaned not in existing:
            existing.add(cleaned)
            added_safe.append(cleaned)

    added_pos: list[str] = []
    for raw in (extra_aggressive_texts or []):
        cleaned = preprocess_for_ml(raw)
        if cleaned and cleaned not in existing:
            existing.add(cleaned)
            added_pos.append(cleaned)

    if not added_safe and not added_pos:
        return list(texts), labels.copy(), list(sources), 0, 0

    augmented_texts = list(texts) + added_safe + added_pos
    augmented_labels = np.concatenate(
        [
            labels,
            np.zeros(len(added_safe), dtype=int),
            np.ones(len(added_pos), dtype=int),
        ]
    )
    augmented_sources = (
        list(sources)
        + ["hard_negative"] * len(added_safe)
        + ["hard_positive"] * len(added_pos)
    )
    return augmented_texts, augmented_labels, augmented_sources, len(added_safe), len(added_pos)


def compute_threshold_sweep(
    labels: np.ndarray,
    probabilities: np.ndarray,
    start: float = 0.50,
    stop: float = 0.90,
    step: float = 0.05,
) -> list[dict]:
    """Compute Precision, Recall, F1, Safe FPR, and Flagged % across thresholds."""
    rows: list[dict] = []
    n_total = max(1, len(labels))
    for thr in np.arange(start, stop + 1e-6, step):
        m = score_at_threshold(labels, probabilities, float(thr))
        flagged_pct = round(100.0 * float((probabilities >= thr).sum()) / n_total, 2)
        rows.append(
            {
                "threshold": round(float(thr), 2),
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "false_positive_rate": m["false_positive_rate"],
                "flagged_pct": flagged_pct,
            }
        )
    return rows


def binary_word_config(dataset1_weight: float) -> dict:
    return {
        "name": "binary_word13_char35", "word": (1, 3), "char": (3, 5),
        "min_df": 3, "max_df": 0.98, "d1_w": dataset1_weight, "binary_words": True,
    }


def tune_feature_and_weight_configs(
    fit_texts: list[str],
    fit_labels: np.ndarray,
    fit_sources: list[str],
    val_texts: list[str],
    val_labels: np.ndarray,
    short_msg_weight: float,
    max_fpr: float,
    base_d1_weight: float,
) -> tuple[dict, list[dict]]:
    """Benchmark TF-IDF n-gram, df, and dataset1-weight combinations on validation split."""
    configs = [
        binary_word_config(base_d1_weight),
        {"name": "baseline_w12_c35_df3", "word": (1, 2), "char": (3, 5), "min_df": 3, "max_df": 0.98, "d1_w": base_d1_weight},
        {"name": "word13_c35_df3", "word": (1, 3), "char": (3, 5), "min_df": 3, "max_df": 0.98, "d1_w": base_d1_weight},
        {"name": "word12_c36_df3", "word": (1, 2), "char": (3, 6), "min_df": 3, "max_df": 0.98, "d1_w": base_d1_weight},
        {"name": "word13_c36_df2_m95", "word": (1, 3), "char": (3, 6), "min_df": 2, "max_df": 0.95, "d1_w": base_d1_weight},
        {"name": "word13_c35_d1w15", "word": (1, 3), "char": (3, 5), "min_df": 3, "max_df": 0.98, "d1_w": 1.5},
        {"name": "word13_c35_d1w30", "word": (1, 3), "char": (3, 5), "min_df": 3, "max_df": 0.98, "d1_w": 3.0},
    ]
    print("\nBenchmarking TF-IDF & sample-weight configs on validation split...")
    results: list[dict] = []
    best_cfg = configs[0]
    best_key = (-1.0, -1.0, -1.0)
    for cfg in configs:
        vec = make_vectorizer(
            word_ngram_range=cfg["word"],
            char_ngram_range=cfg["char"],
            min_df=cfg["min_df"],
            max_df=cfg["max_df"],
            binary_words=cfg.get("binary_words", False),
        )
        X_fit = vec.fit_transform(fit_texts)
        X_val = vec.transform(val_texts)
        weights = build_sample_weights(fit_texts, fit_sources, cfg["d1_w"], short_msg_weight)
        clf = build_logistic_regression(2.0, class_weight=None)
        clf.fit(X_fit, fit_labels, sample_weight=weights)
        val_probs = aggressive_probabilities(clf, X_val)
        thr, val_m = choose_threshold(val_labels, val_probs, max_fpr=max_fpr)
        row = {**cfg, "features": int(X_fit.shape[1]), "threshold": round(thr, 4), **val_m}
        results.append(row)
        print(
            f"  {cfg['name']:<21} | feat={X_fit.shape[1]:>7,} | d1_w={cfg['d1_w']:.1f} "
            f"| thr={thr:.3f} | F1={val_m['f1']:.4f} | Rec={val_m['recall']:.4f} "
            f"| AUC={val_m['roc_auc']:.4f} | ECE={val_m['ece']:.4f} | FPR={val_m['false_positive_rate']:.4f}"
        )
        key = (val_m["f1"], val_m["roc_auc"], -val_m["ece"])
        if val_m["false_positive_rate"] <= max_fpr and key > best_key:
            best_key = key
            best_cfg = cfg
    print(f"Selected feature config: {best_cfg['name']}")
    return best_cfg, results


def train_subtype_classifier(
    vectorizer: FeatureUnion,
    train_texts: list[str],
    train_labels: np.ndarray,
    train_subtypes: list[str],
    test_texts: list[str],
    test_labels: np.ndarray,
    test_subtypes: list[str],
) -> tuple[LogisticRegression | None, dict]:
    """Train a lightweight multi-class subtype classifier sharing the main vectorizer."""
    pos_train = [
        (t, s)
        for t, y, s in zip(train_texts, train_labels, train_subtypes)
        if y == 1 and s not in {"safe", "unknown", ""}
    ]
    counts = Counter(s for _, s in pos_train)
    valid_classes = {s for s, c in counts.items() if c >= MIN_SUBTYPE_SAMPLES}
    if len(valid_classes) < 2:
        return None, {"enabled": False}

    tr_t = [t for t, s in pos_train if s in valid_classes]
    tr_s = [s for _, s in pos_train if s in valid_classes]
    te_pairs = [
        (t, s)
        for t, y, s in zip(test_texts, test_labels, test_subtypes)
        if y == 1 and s in valid_classes
    ]
    te_t = [t for t, _ in te_pairs]
    te_s = [s for _, s in te_pairs]

    X_tr = vectorizer.transform(tr_t)
    X_te = vectorizer.transform(te_t)

    clf = LogisticRegression(
        C=2.0,
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
        random_state=RANDOM_STATE,
    )
    t0 = time.perf_counter()
    clf.fit(X_tr, tr_s)
    train_s = round(time.perf_counter() - t0, 2)
    preds = clf.predict(X_te)

    metrics = {
        "enabled": True,
        "classes": sorted(valid_classes),
        "train_samples": len(tr_s),
        "test_samples": len(te_s),
        "accuracy": round(float(accuracy_score(te_s, preds)), 4),
        "macro_f1": round(float(f1_score(te_s, preds, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(te_s, preds, average="weighted", zero_division=0)), 4),
        "train_time_seconds": train_s,
    }
    return clf, metrics


def run_cv_summary(
    factory,
    full_train_features,
    full_train_labels: np.ndarray,
    full_train_weights: np.ndarray,
    subtypes=None,
) -> dict:
    """5-fold stratified CV on the full training partition to verify stability."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    params = {"sample_weight": full_train_weights}
    if subtypes is not None:
        # scikit-learn slices this fit parameter along with the fold indices.
        params["subtypes"] = subtypes
    scores = cross_validate(
        factory(),
        full_train_features,
        full_train_labels,
        cv=cv,
        scoring=("roc_auc", "average_precision", "f1", "neg_brier_score"),
        params=params,
        n_jobs=1,
    )
    return {
        "folds": 5,
        "roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
        "roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
        "pr_auc_mean": round(float(scores["test_average_precision"].mean()), 4),
        "pr_auc_std": round(float(scores["test_average_precision"].std()), 4),
        "f1_mean": round(float(scores["test_f1"].mean()), 4),
        "f1_std": round(float(scores["test_f1"].std()), 4),
        "brier_mean": round(float(-scores["test_neg_brier_score"].mean()), 4),
        "brier_std": round(float(scores["test_neg_brier_score"].std()), 4),
    }


def write_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def backup_live_artifacts() -> Path | None:
    """Back up existing live model artifacts before replacing them."""
    existing = [
        MODEL_DIR / name
        for name in ("model.pkl", "vectorizer.pkl", "category_model.pkl", "model_metadata.json")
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
            f"  param={str(param):<7} | thr={thresh:.3f} | val_F1={val_m['f1']:.4f} "
            f"| val_Rec={val_m['recall']:.4f} | val_FPR={val_m['false_positive_rate']:.4f} "
            f"| AUC={val_m['roc_auc']:.4f} | Brier={val_m['brier_score']:.4f} | ECE={val_m['ece']:.4f}"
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
    parser.add_argument("--data", type=Path, default=DATA_FILE, help="CSV with text,label[,source,subtype] columns")
    parser.add_argument("--max-fpr", type=float, default=MAX_VALIDATION_FALSE_POSITIVE_RATE)
    parser.add_argument("--max-warn-fpr", type=float, default=MAX_WARN_VALIDATION_FPR)
    parser.add_argument("--dataset1-weight", type=float, default=DEFAULT_DATASET1_WEIGHT)
    parser.add_argument("--short-msg-weight", type=float, default=DEFAULT_SHORT_MSG_WEIGHT)
    parser.add_argument("--binary-words", action="store_true",
                        help="Use the validated binary word + character TF-IDF configuration without a feature sweep.")
    parser.add_argument("--skip-cv", action="store_true", help="Skip 5-fold CV summary for faster runs.")
    parser.add_argument("--no-export", action="store_true", help="Benchmark without overwriting model/ artifacts.")
    args = parser.parse_args()

    frame = load_data_frame(args.data)
    texts, labels, sources, subtypes, class_counts = training_arrays(frame)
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
    raw_train_subtypes = [subtypes[i] for i in train_indices]
    test_texts = [texts[i] for i in test_indices]
    test_labels = labels[test_indices]
    test_sources = [sources[i] for i in test_indices]
    test_subtypes = [subtypes[i] for i in test_indices]

    fit_texts, fit_labels, fit_sources, fit_added_neg, fit_added_pos = augment_training_split(
        raw_fit_texts,
        raw_fit_labels,
        raw_fit_sources,
        HARD_NEGATIVE_SAFE_EXAMPLES,
        HARD_POSITIVE_ABUSE_EXAMPLES,
    )
    full_train_texts, full_train_labels, full_train_sources, train_added_neg, train_added_pos = augment_training_split(
        raw_train_texts,
        raw_train_labels,
        raw_train_sources,
        HARD_NEGATIVE_SAFE_EXAMPLES,
        HARD_POSITIVE_ABUSE_EXAMPLES,
    )

    if args.binary_words:
        best_feat_cfg = binary_word_config(args.dataset1_weight)
        feature_tuning_results = []
    else:
        best_feat_cfg, feature_tuning_results = tune_feature_and_weight_configs(
            fit_texts, fit_labels, fit_sources, validation_texts, validation_labels,
            args.short_msg_weight, args.max_fpr, args.dataset1_weight,
        )
    active_d1_weight = best_feat_cfg["d1_w"]

    fit_weights = build_sample_weights(
        fit_texts, fit_sources, active_d1_weight, args.short_msg_weight
    )
    full_train_weights = build_sample_weights(
        full_train_texts, full_train_sources, active_d1_weight, args.short_msg_weight
    )

    print(f"\nscikit-learn version: {sklearn.__version__}")
    print(f"Dataset: {args.data} | {len(texts):,} unique, non-conflicting examples; labels={class_counts}")
    print(
        f"Sample weights: dataset1={active_d1_weight:.2f}, "
        f"short(<={SHORT_MSG_MAX_WORDS} words)={args.short_msg_weight:.2f}"
    )
    print(
        f"Split: fit={len(fit_texts):,} (+{fit_added_neg} hard-neg, +{fit_added_pos} hard-pos), "
        f"validation={len(validation_texts):,}, test={len(test_texts):,}"
    )

    print(
        f"\nFitting tuned TF-IDF FeatureUnion (word {best_feat_cfg['word']} + "
        f"char_wb {best_feat_cfg['char']}, min_df={best_feat_cfg['min_df']}, max_df={best_feat_cfg['max_df']})..."
    )
    val_vectorizer = make_vectorizer(
        word_ngram_range=best_feat_cfg["word"],
        char_ngram_range=best_feat_cfg["char"],
        min_df=best_feat_cfg["min_df"],
        max_df=best_feat_cfg["max_df"],
        binary_words=best_feat_cfg.get("binary_words", False),
    )
    fit_features = val_vectorizer.fit_transform(fit_texts)
    val_features = val_vectorizer.transform(validation_texts)

    final_vectorizer = make_vectorizer(
        word_ngram_range=best_feat_cfg["word"],
        char_ngram_range=best_feat_cfg["char"],
        min_df=best_feat_cfg["min_df"],
        max_df=best_feat_cfg["max_df"],
        binary_words=best_feat_cfg.get("binary_words", False),
    )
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
            "calibrated_lr_bal",
            f"CalibratedLR(C={best_lr_bal_c},sig)",
            lambda: build_calibrated_lr(best_lr_bal_c, class_weight="balanced"),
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
            "SoftVote(LRu+CalLR+SVC)",
            lambda: build_calibrated_ensemble(best_lr_unbal_c, best_lr_bal_c, best_svc_c),
        ),
    ]

    # Preserve row alignment after augmentation. The binary label marks
    # all safe rows, including added hard negatives, inside SubtypeDetector.
    fit_tags = [subtypes[i] for i in fit_indices] + ["general"] * (fit_added_neg + fit_added_pos)
    train_tags = raw_train_subtypes + ["general"] * (train_added_neg + train_added_pos)
    if len({tag for tag, label in zip(fit_tags, fit_labels, strict=True) if label and tag != "general"}) > 1:
        model_specs.append((
            "subtype_detector", "Multinomial LR (safe + subtypes)",
            lambda: SubtypeDetector(
                LogisticRegression(C=2.0, solver="lbfgs", max_iter=250, tol=5e-5,
                                   random_state=RANDOM_STATE),
            ),
        ))

    benchmark_results = []
    fitted_final_models = {}
    val_probabilities_map = {}
    test_probabilities_map = {}

    print(f"\nBenchmarking {len(model_specs)} classifiers on held-out test set...")
    for model_key, display_name, factory in model_specs:
        t0 = time.perf_counter()
        val_clf = factory()
        fit_params = {"subtypes": fit_tags} if model_key == "subtype_detector" else {}
        val_clf.fit(fit_features, fit_labels, sample_weight=fit_weights, **fit_params)
        val_probs = aggressive_probabilities(val_clf, val_features)
        calibrated_threshold, val_metrics = choose_threshold(
            validation_labels, val_probs, max_fpr=args.max_fpr
        )

        final_clf = factory()
        train_params = {"subtypes": train_tags} if model_key == "subtype_detector" else {}
        final_clf.fit(full_train_features, full_train_labels, sample_weight=full_train_weights, **train_params)
        train_time_s = round(time.perf_counter() - t0, 2)

        test_probs = aggressive_probabilities(final_clf, test_features)
        test_metrics = score_at_threshold(test_labels, test_probs, calibrated_threshold)
        latency_ms = measure_inference_latency_ms(final_vectorizer, final_clf, test_texts)

        fitted_final_models[model_key] = final_clf
        val_probabilities_map[model_key] = val_probs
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
            f"| Brier={test_metrics['brier_score']:.4f} | ECE={test_metrics['ece']:.4f} "
            f"| FPR={test_metrics['false_positive_rate']:.4f} | Lat={latency_ms:.3f}ms"
        )

    # Prefer well-calibrated high-F1 models (ECE <= 0.025 when within 0.004 F1 of peak)
    # so displayed confidence scores and warn/block thresholds are trustworthy in real time.
    eligible_models = [
        r for r in benchmark_results
        if r["validation_metrics"]["false_positive_rate"] <= args.max_fpr
    ]
    pool = eligible_models if eligible_models else benchmark_results
    max_val_f1 = max(r["validation_metrics"]["f1"] for r in pool)
    well_calibrated_near_best = [
        r for r in pool
        if r["validation_metrics"]["f1"] >= max_val_f1 - 0.004
        and r["validation_metrics"]["ece"] <= 0.025
    ]
    select_pool = well_calibrated_near_best if well_calibrated_near_best else pool
    winner = max(
        select_pool,
        key=lambda r: (
            r["validation_metrics"]["f1"],
            -r["validation_metrics"]["ece"],
            r["validation_metrics"]["roc_auc"],
            -r["validation_metrics"]["brier_score"],
        ),
    )
    winner["is_selected"] = True
    winning_key = winner["model_key"]
    winning_clf = fitted_final_models[winning_key]
    winning_val_probs = val_probabilities_map[winning_key]
    winning_test_probs = test_probabilities_map[winning_key]
    winning_factory = dict((k, f) for k, _, f in model_specs)[winning_key]

    warn_threshold, warn_val_metrics = choose_warn_threshold(
        validation_labels, winning_val_probs, winner["threshold"], max_warn_fpr=args.max_warn_fpr
    )
    runtime = calibrate_runtime(
        frame.iloc[validation_indices]["text"], validation_labels, winning_val_probs,
        args.max_fpr, args.max_warn_fpr,
    )
    print(f"Rules + ML validation: {runtime}")
    warn_test_metrics = score_at_threshold(test_labels, winning_test_probs, warn_threshold)
    per_source_metrics = score_by_source(
        test_labels, winning_test_probs, test_sources, winner["threshold"]
    )
    per_length_metrics = score_by_length(
        test_labels, winning_test_probs, test_texts, winner["threshold"]
    )
    threshold_sweep_test = compute_threshold_sweep(test_labels, winning_test_probs)

    print("\nThreshold Sweep on Held-Out Test Split (0.50 -> 0.90, step 0.05):")
    print("  Thresh |   Prec |    Rec |     F1 | SafeFPR | Flagged%")
    print("  -------+--------+--------+--------+---------+---------")
    for r in threshold_sweep_test:
        print(
            f"  {r['threshold']:>6.2f} | {r['precision']:>6.4f} | {r['recall']:>6.4f} "
            f"| {r['f1']:>6.4f} |  {r['false_positive_rate']:>6.4f} |  {r['flagged_pct']:>6.2f}%"
        )

    print(
        f"\nSelected best model: {winner['model_name']} "
        f"(block_thr={winner['threshold']:.4f}, warn_thr={warn_threshold:.4f}, "
        f"test Acc={winner['accuracy']:.4f}, F1={winner['f1']:.4f}, Rec={winner['recall']:.4f}, "
        f"AUC={winner['roc_auc']:.4f}, Brier={winner['brier_score']:.4f}, ECE={winner['ece']:.4f}, "
        f"FPR={winner['false_positive_rate']:.4f}, Lat={winner['avg_inference_latency_ms']:.3f}ms)"
    )
    print(
        f"Soft-WARN band ({warn_threshold:.3f}..{winner['threshold']:.3f}): "
        f"combined WARN+BLOCK test Rec={warn_test_metrics['recall']:.4f}, "
        f"FPR={warn_test_metrics['false_positive_rate']:.4f}, F1={warn_test_metrics['f1']:.4f}"
    )

    print("\nWinning model held-out metrics by dataset source:")
    for src, sm in per_source_metrics.items():
        print(
            f"  {src:<10} (n={sm['count']:>5}, safe={sm['safe_count']:>4}, aggr={sm['aggressive_count']:>5}) "
            f"| Acc={sm['accuracy']:.4f} | Prec={sm['precision']:.4f} | Rec={sm['recall']:.4f} "
            f"| F1={sm['f1']:.4f} | AUC={sm['roc_auc']:.4f} | ECE={sm['ece']:.4f} | FPR={sm['false_positive_rate']:.4f}"
        )

    print("\nWinning model held-out metrics by message length:")
    for bname, lm in per_length_metrics.items():
        print(
            f"  {bname:<13} (n={lm['count']:>5}, safe={lm['safe_count']:>4}, aggr={lm['aggressive_count']:>5}) "
            f"| Rec={lm['recall']:.4f} | FPR={lm['false_positive_rate']:.4f} | F1={lm['f1']:.4f}"
        )

    cv_summary = None
    if not args.skip_cv:
        print("\nRunning 5-fold Stratified CV on full training partition...")
        cv_summary = run_cv_summary(
            winning_factory, full_train_features, full_train_labels, full_train_weights,
            subtypes=train_tags if winning_key == "subtype_detector" else None,
        )
        print(
            f"  5-fold CV | AUC={cv_summary['roc_auc_mean']:.4f}±{cv_summary['roc_auc_std']:.4f} "
            f"| PR={cv_summary['pr_auc_mean']:.4f}±{cv_summary['pr_auc_std']:.4f} "
            f"| F1@0.5={cv_summary['f1_mean']:.4f}±{cv_summary['f1_std']:.4f} "
            f"| Brier={cv_summary['brier_mean']:.4f}±{cv_summary['brier_std']:.4f}"
        )

    print("\nTraining secondary multi-class subtype classifier (sharing vectorizer)...")
    category_clf, category_metrics = train_subtype_classifier(
        final_vectorizer,
        raw_train_texts,
        raw_train_labels,
        raw_train_subtypes,
        test_texts,
        test_labels,
        test_subtypes,
    )
    if category_metrics.get("enabled"):
        print(
            f"  Subtype head ({len(category_metrics['classes'])} classes) | "
            f"Acc={category_metrics['accuracy']:.4f} | MacroF1={category_metrics['macro_f1']:.4f} | "
            f"WeightedF1={category_metrics['weighted_f1']:.4f} | fit={category_metrics['train_time_seconds']:.2f}s"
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
    if category_clf is not None:
        joblib.dump(category_clf, MODEL_DIR / "category_model.pkl", compress=3)
    else:
        # The previous head is incompatible with a newly fitted vocabulary.
        (MODEL_DIR / "category_model.pkl").unlink(missing_ok=True)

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
        **runtime,
        "model_key": winning_key,
        "model_name": winner["model_name"],
        "sklearn_version": sklearn.__version__,
        "preprocessing": "text_preprocessing.preprocess_for_ml",
        "vectorizer": best_feat_cfg["name"],
        "vectorizer_config": {
            "word_ngram_range": list(best_feat_cfg["word"]),
            "char_ngram_range": list(best_feat_cfg["char"]),
            "min_df": best_feat_cfg["min_df"],
            "max_df": best_feat_cfg["max_df"],
            "binary_words": best_feat_cfg.get("binary_words", False),
            "word_weight": final_vectorizer.transformer_weights["word"],
        },
        "dataset": dataset_name,
        "dataset_size": len(texts),
        "class_counts": class_counts,
        "sample_weights": {
            "dataset1": float(active_d1_weight),
            "dataset2": 1.0,
            "dataset4": 1.0,
            "short_message_max_words": SHORT_MSG_MAX_WORDS,
            "short_message_multiplier": float(args.short_msg_weight),
            "hard_negative": 1.0,
            "hard_positive": 1.0,
        },
        "hard_negative_examples_added": train_added_neg,
        "hard_positive_examples_added": train_added_pos,
        "feature_tuning_results": feature_tuning_results,
        "threshold_sweep_test": threshold_sweep_test,
        "train_size": len(full_train_texts),
        "validation_size": len(validation_texts),
        "test_size": len(test_texts),
        "random_state": RANDOM_STATE,
        "training_date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "threshold": winner["threshold"],
        "warn_threshold": warn_threshold,
        "threshold_selection": (
            "maximum validation recall with safe-message false-positive rate <= "
            f"{args.max_fpr:.2f}; prefers calibrated models (ECE <= 0.025) within 0.004 F1"
        ),
        "warn_threshold_selection": (
            f"maximum validation recall below block threshold with FPR <= {args.max_warn_fpr:.2f}"
        ),
        "selected_hyperparameters": {
            "lr_unbalanced_c": best_lr_unbal_c,
            "lr_balanced_c": best_lr_bal_c,
            "calibrated_svc_c": best_svc_c,
            "sgd_alpha": best_sgd_alpha,
        },
        "cv_5fold_summary": cv_summary,
        "validation_metrics": winner["validation_metrics"],
        "warn_validation_metrics": warn_val_metrics,
        "warn_test_metrics": warn_test_metrics,
        "test_metrics": {
            "threshold": winner["threshold"],
            "accuracy": winner["accuracy"],
            "precision": winner["precision"],
            "recall": winner["recall"],
            "f1": winner["f1"],
            "roc_auc": winner["roc_auc"],
            "pr_auc": winner["pr_auc"],
            "brier_score": winner["brier_score"],
            "ece": winner["ece"],
            "false_positive_rate": winner["false_positive_rate"],
            "confusion_matrix": winner["confusion_matrix"],
        },
        "test_metrics_by_source": per_source_metrics,
        "test_metrics_by_length": per_length_metrics,
        "subtype_classifier": category_metrics,
        "avg_inference_latency_ms": winner["avg_inference_latency_ms"],
        "feature_count": int(full_train_features.shape[1]),
        "labels": {"0": "SAFE", "1": "AGGRESSIVE"},
    }
    write_json(MODEL_DIR / "model_metadata.json", metadata)

    benchmark_payload = {
        "generated_at": metadata["training_date"],
        "sklearn_version": sklearn.__version__,
        "preprocessing": metadata["preprocessing"],
        "vectorizer": metadata["vectorizer"],
        "dataset": dataset_name,
        "sample_weights": metadata["sample_weights"],
        "test_size": len(test_texts),
        "max_validation_fpr": args.max_fpr,
        "selected_model_key": winning_key,
        "selected_model_name": winner["model_name"],
        "warn_threshold": warn_threshold,
        "cv_5fold_summary": cv_summary,
        "subtype_classifier": category_metrics,
        "models": benchmark_results,
        "selected_test_metrics_by_source": per_source_metrics,
        "selected_test_metrics_by_length": per_length_metrics,
    }
    write_json(MODEL_DIR / "benchmark_results.json", benchmark_payload)
    print(f"Exported live artifacts to {MODEL_DIR}")


if __name__ == "__main__":
    main()
