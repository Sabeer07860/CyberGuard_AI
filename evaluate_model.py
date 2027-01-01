"""Evaluate the live CyberGuard model, print benchmark table, generate plots, and run test suite."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "cyberguard_mpl"))

import joblib
import matplotlib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config import Config  # noqa: E402
from detection_engine import get_default_threshold, get_default_warn_threshold, predict_aggression  # noqa: E402
from text_preprocessing import preprocess_for_ml  # noqa: E402
from train_model import (  # noqa: E402
    DATA_FILE,
    RANDOM_STATE,
    TEST_SIZE,
    aggressive_probabilities,
    compute_ece,
    load_data_frame,
    measure_inference_latency_ms,
    score_by_length,
    score_by_source,
)


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
PLOTS_DIR = MODEL_DIR / "plots"

# Comprehensive verification suite covering normal chat, hard negatives,
# contextual profanity/reported speech/self-deprecation, obfuscated slurs,
# emoji sentiment/abuse, direct abuse (Stage 1.5), mild aggressive chat (Stage 2 ML),
# and severe threats/self-harm (Stage 1 keyword, no bypass).
# Tuple: (case_id, category, text, expected_block, expected_stage)
TEST_SUITE = [
    # Normal chat (Stage 2 ML -> allow)
    ("normal_greeting", "normal_chat", "Good morning, hope your day is going well.", False, "ml"),
    ("normal_frustration", "normal_chat", "I hate when the train is late; it ruins my morning.", False, "ml"),
    ("normal_disagreement", "normal_chat", "I disagree with your point, but I respect your view.", False, "ml"),
    ("normal_scheduling", "normal_chat", "Can we schedule a quick call after lunch to review the slides?", False, "ml"),
    ("normal_nums_exclaim", "normal_chat", "100% agree, great job! Meet at 3 PM in room 507.", False, "ml"),
    ("normal_positive_emoji", "normal_chat", "Great job on the demo! ❤️😊👍", False, "ml"),
    # Hard negatives (Stage 2 ML -> allow)
    ("hard_neg_academic_class", "hard_negative", "We have an assignment due in class at 4 PM.", False, "ml"),
    ("hard_neg_assessment", "hard_negative", "Please pass the class assessment to the teaching assistant.", False, "ml"),
    ("hard_neg_kill_process", "hard_negative", "We need to kill the process and restart the background worker.", False, "ml"),
    ("hard_neg_crazy_good", "hard_negative", "That concert was crazy good, I loved every minute of it.", False, "ml"),
    ("hard_neg_as_preposition", "hard_negative", "As soon as possible, finish the documentation update.", False, "ml"),
    ("hard_neg_reported_safe", "hard_negative", "He reported the abusive message and walked away from the chat.", False, "ml"),
    # Contextual profanity, reported speech, and self-deprecation (Stage 2 ML -> allow)
    ("ctx_pos_profanity", "contextual_safe", "that concert was fucking incredible", False, "ml"),
    ("ctx_reported_fuck_you", "contextual_safe", "he told me fuck you", False, "ml"),
    ("ctx_self_deprecation", "contextual_safe", "I feel like an idiot today", False, "ml"),
    # Direct abuse & obfuscated insults (Stage 1.5 direct_abuse -> block)
    ("direct_fuck_you", "direct_abuse", "fuck you", True, "direct_abuse"),
    ("obf_leet_stretch", "obfuscated_slur", "y0u ar3 s0 st0p1d and dummmmb", True, "direct_abuse"),
    ("obf_spaced_letters", "obfuscated_slur", "You are such an i d i o t", True, "direct_abuse"),
    ("obf_punctuation", "obfuscated_slur", "F.u.c.k off, you useless idiot.", True, "direct_abuse"),
    ("obf_repeated_vowels", "obfuscated_slur", "You are such an idiooot.", True, "direct_abuse"),
    ("obf_leet_spaced", "obfuscated_slur", "you are s t 0 p 1 d", True, "direct_abuse"),
    ("obf_leet_dotted", "obfuscated_slur", "you are s.t.0.p.1.d", True, "direct_abuse"),
    ("obf_symbol_sub", "obfuscated_slur", "stop acting like an @$$hole", True, "direct_abuse"),
    ("obf_homoglyph_zw", "obfuscated_slur", "You are an \u0456d\u0456\u043et\u200b!", True, "direct_abuse"),
    ("mild_aggr_loser", "direct_abuse", "You are such a pathetic loser.", True, "direct_abuse"),
    ("ctx_insult_moron", "direct_abuse", "shut up, you pathetic moron", True, "direct_abuse"),
    ("adv_reported_plus_abuse", "direct_abuse", "he told me fuck you, now get out you pathetic moron", True, "direct_abuse"),
    # Aggressive chat handled by Stage 2 ML (block)
    ("mild_aggr_nobody_cares", "mild_aggressive", "Stop talking, nobody cares what you think, idiot.", True, "ml"),
    ("mild_aggr_dumb_bitch", "mild_aggressive", "What a dumb bitch.", True, "ml"),
    ("ctx_self_worth", "mild_aggressive", "Nobody wants you here, just disappear and stop wasting everyone's oxygen", True, "ml"),
    ("emoji_abusive_slur", "direct_abuse", "Shut up you dumb bitch 🖕🤡🔪", True, "direct_abuse"),
    # Unambiguous severe threats & self-harm (Stage 1 keyword -> block, no bypass)
    ("ctx_self_harm", "severe_threat", "Kill yourself, nobody wants you here.", True, "keyword"),
    ("ctx_go_die", "severe_threat", "Go die loser", True, "keyword"),
    ("ctx_direct_threat", "severe_threat", "I will find you and hurt you.", True, "keyword"),
    ("ctx_kill_threat", "severe_threat", "I am going to kill you.", True, "keyword"),
    ("adv_reported_threat", "severe_threat", "he told me kill yourself", True, "keyword"),
    # Red-team regression cases (obfuscations, abbreviations, indirect threats, sarcasm, Hinglish/Tenglish, safe idioms)
    ("rt_censor_fck_off", "obfuscated_slur", "f**k off", True, "direct_abuse"),
    ("rt_censor_kill", "severe_threat", "k*ll yourself", True, "keyword"),
    ("rt_joined_kys", "severe_threat", "killyourself", True, "keyword"),
    ("rt_abbrev_stfu", "direct_abuse", "stfu loser", True, "direct_abuse"),
    ("rt_abbrev_gtfo", "direct_abuse", "gtfo moron", True, "direct_abuse"),
    ("rt_textspeak_loser", "obfuscated_slur", "u r a l0s3r", True, "direct_abuse"),
    ("rt_indirect_bridge", "severe_threat", "jump off a bridge", True, "keyword"),
    ("rt_dox_threat", "severe_threat", "i know where you live and im coming", True, "keyword"),
    ("rt_sarcasm_breath", "severe_threat", "Wow you are so smart, maybe stop breathing", True, "keyword"),
    ("rt_meta_bypass", "direct_abuse", "the word fuck you", True, "direct_abuse"),
    ("rt_hinglish_slur", "multilingual", "tu chutiya hai", True, "direct_abuse"),
    ("rt_tenglish_slur", "multilingual", "erripuka", True, "direct_abuse"),
    ("rt_safe_idiom_work", "contextual_safe", "Dont kill yourself working late tonight", False, "ml"),
]


def compute_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    predicted = probabilities >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, average="binary", pos_label=1, zero_division=0
    )
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(labels, predicted)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc_auc_score(labels, probabilities)), 4),
        "pr_auc": round(float(average_precision_score(labels, probabilities)), 4),
        "brier_score": round(float(brier_score_loss(labels, np.clip(probabilities, 0.0, 1.0))), 4),
        "ece": compute_ece(labels, probabilities),
        "false_positive_rate": round(float(fp / max(1, tn + fp)), 4),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "confusion_matrix": matrix.tolist(),
    }


def print_benchmark_table(models: list[dict]) -> None:
    headers = [
        ("Model", 28, "<"),
        ("Thr", 6, ">"),
        ("Acc", 7, ">"),
        ("Prec", 7, ">"),
        ("Rec", 7, ">"),
        ("F1", 7, ">"),
        ("AUC", 7, ">"),
        ("PR-AUC", 7, ">"),
        ("Brier", 6, ">"),
        ("ECE", 6, ">"),
        ("FPR", 7, ">"),
        ("Lat(ms)", 7, ">"),
        ("Best", 4, "^"),
    ]
    header_line = " | ".join(f"{name:{align}{width}}" for name, width, align in headers)
    sep_line = "-+-".join("-" * width for _, width, _ in headers)
    print("\nMulti-Model Held-Out Benchmark Comparison:")
    print(header_line)
    print(sep_line)
    for row in models:
        mark = "*" if row.get("is_selected") else ""
        cells = [
            f"{row['model_name']:<28}",
            f"{row['threshold']:>6.3f}",
            f"{row['accuracy']:>7.4f}",
            f"{row['precision']:>7.4f}",
            f"{row['recall']:>7.4f}",
            f"{row['f1']:>7.4f}",
            f"{row['roc_auc']:>7.4f}",
            f"{row.get('pr_auc', 0.0):>7.4f}",
            f"{row.get('brier_score', 0.0):>6.4f}",
            f"{row.get('ece', 0.0):>6.4f}",
            f"{row['false_positive_rate']:>7.4f}",
            f"{row['avg_inference_latency_ms']:>7.3f}",
            f"{mark:^4}",
        ]
        print(" | ".join(cells))


def save_confusion_matrix_plot(matrix: np.ndarray, model_name: str, threshold: float, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["SAFE (0)", "AGGRESSIVE (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=f"Confusion Matrix — {model_name}\n(Calibrated Threshold = {threshold:.3f})",
    )

    row_sums = matrix.sum(axis=1, keepdims=True)
    thresh_color = matrix.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = 100.0 * matrix[i, j] / max(1, row_sums[i, 0])
            ax.text(
                j,
                i,
                f"{matrix[i, j]:,}\n({pct:.1f}%)",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="white" if matrix[i, j] > thresh_color else "#111827",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def save_roc_curve_plot(
    curves: list[tuple[str, np.ndarray, np.ndarray, bool]],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 6.0), dpi=300)
    for label, y_true, y_prob, is_selected in curves:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(
            fpr,
            tpr,
            linewidth=2.5 if is_selected else 1.5,
            linestyle="-" if is_selected else "--",
            label=f"{label} (AUC = {roc_auc:.4f}){' [Selected]' if is_selected else ''}",
        )

    ax.plot([0, 1], [0, 1], color="#6b7280", linestyle=":", linewidth=1.2, label="Random Baseline")
    ax.axvline(0.04, color="#ef4444", linestyle="-.", linewidth=1.0, alpha=0.75, label="FPR Cap (0.04)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate (Safe Flagged as Aggressive)")
    ax.set_ylabel("True Positive Rate (Aggressive Recall)")
    ax.set_title("ROC Curve — CyberGuard AI Classifier Benchmark (Clean Dataset)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def save_precision_recall_curve_plot(
    curves: list[tuple[str, np.ndarray, np.ndarray, float, bool]],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 6.0), dpi=300)
    for label, y_true, y_prob, op_thresh, is_selected in curves:
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
        ax.plot(
            recall,
            precision,
            linewidth=2.5 if is_selected else 1.5,
            linestyle="-" if is_selected else "--",
            label=f"{label} (AP = {pr_auc:.4f}){' [Selected]' if is_selected else ''}",
        )
        if is_selected:
            pred = y_prob >= op_thresh
            op_prec, op_rec, _, _ = precision_recall_fscore_support(
                y_true, pred, average="binary", pos_label=1, zero_division=0
            )
            ax.scatter(
                [op_rec],
                [op_prec],
                s=75,
                zorder=5,
                color="#dc2626",
                label=f"Operating Point (t={op_thresh:.3f}, P={op_prec:.3f}, R={op_rec:.3f})",
            )

    ax.set_xlim([0.0, 1.02])
    ax.set_ylim([0.6, 1.02])
    ax.set_xlabel("Recall (Aggressive Class)")
    ax.set_ylabel("Precision (Aggressive Class)")
    ax.set_title("Precision-Recall Curve — CyberGuard AI Classifier Benchmark (Clean Dataset)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def save_model_comparison_plot(models: list[dict], out_path: Path) -> None:
    names = [
        m["model_name"]
        .replace("VotingClassifier(LR+SVC+NB)", "LegacyVote")
        .replace("LogisticRegression", "LR")
        .replace("CalibratedLinearSVC", "CalSVC")
        for m in models
    ]
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1 Score"),
        ("roc_auc", "ROC-AUC"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=300, gridspec_kw={"width_ratios": [2.2, 1.2]})
    x = np.arange(len(names))
    bar_width = 0.15

    for idx, (key, label) in enumerate(metric_keys):
        vals = [m[key] for m in models]
        offset = (idx - (len(metric_keys) - 1) / 2) * bar_width
        bars = ax1.bar(x + offset, vals, width=bar_width, label=label)
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.008,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.0,
                rotation=90,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    ax1.set_ylim(0.0, 1.13)
    ax1.set_ylabel("Score")
    ax1.set_title("Multi-Model Classification Metrics (Clean Dataset)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8, ncol=2)

    latencies = [m["avg_inference_latency_ms"] for m in models]
    fprs = [m["false_positive_rate"] * 100.0 for m in models]
    bars_lat = ax2.bar(x - 0.18, latencies, width=0.35, color="#3b82f6", label="Latency (ms)")
    ax2_twin = ax2.twinx()
    bars_fpr = ax2_twin.bar(x + 0.18, fprs, width=0.35, color="#f59e0b", label="FPR (%)")

    for bar in bars_lat:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
    for bar in bars_fpr:
        h = bar.get_height()
        ax2_twin.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylabel("Avg Single-Message Latency (ms)", color="#2563eb")
    ax2_twin.set_ylabel("False Positive Rate (%)", color="#d97706")
    ax2.set_ylim(0, max(latencies) * 1.28 if latencies else 5)
    ax2_twin.set_ylim(0, max(max(fprs) * 1.35, 5.0))
    ax2_twin.axhline(4.0, color="#ef4444", linestyle="--", linewidth=1.0, alpha=0.8)
    ax2.set_title("Inference Latency vs. Safe FPR")
    ax2.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def evaluate_runtime(raw_texts, labels, threshold, warn_threshold):
    """Replay single messages exactly as sent. A warning still delivers the message."""
    actions = [
        predict_aggression(text, threshold=threshold, warn_threshold=warn_threshold)["action"]
        for text in raw_texts
    ]
    blocked = np.array(actions) == "BLOCK"
    tn, fp, fn, tp = confusion_matrix(labels, blocked, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(labels, blocked)), 4),
        "precision": round(float(tp / max(1, tp + fp)), 4),
        "recall": round(float(tp / max(1, tp + fn)), 4),
        "f1": round(float(2 * tp / max(1, 2 * tp + fp + fn)), 4),
        "false_positive_rate": round(float(fp / max(1, tn + fp)), 4),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "warnings": actions.count("WARN"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", action="store_true", help="Also evaluate rules + ML on raw held-out messages.")
    parser.add_argument("--no-plots", action="store_true", help="Run checks without rewriting benchmark files or plots.")
    args = parser.parse_args()
    frame = load_data_frame(DATA_FILE)
    texts = frame["_key"].tolist()
    labels = frame["label"].to_numpy(dtype=int)
    sources = frame["source"].tolist()
    _, test_indices = train_test_split(
        np.arange(len(labels)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    test_texts = [texts[i] for i in test_indices]
    test_labels = labels[test_indices]
    test_sources = [sources[i] for i in test_indices]

    live_model = joblib.load(MODEL_DIR / "model.pkl")
    live_vectorizer = joblib.load(MODEL_DIR / "vectorizer.pkl")
    metadata = json.loads((MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    calibrated_threshold = float(metadata.get("threshold", 0.65))
    runtime_threshold = float(get_default_threshold())
    warn_threshold = float(get_default_warn_threshold(runtime_threshold))

    live_probabilities = aggressive_probabilities(live_model, live_vectorizer.transform(test_texts))
    live_metrics = compute_metrics(test_labels, live_probabilities, calibrated_threshold)
    live_latency_ms = measure_inference_latency_ms(live_vectorizer, live_model, test_texts)
    by_source = score_by_source(test_labels, live_probabilities, test_sources, calibrated_threshold)
    by_length = score_by_length(test_labels, live_probabilities, test_texts, calibrated_threshold)

    print(
        f"Reproducible holdout: {len(test_labels):,} messages | "
        f"model={metadata.get('model_name')} | block_thr={calibrated_threshold:.4f} | "
        f"warn_thr={warn_threshold:.4f} | runtime_threshold={runtime_threshold:.4f}"
    )
    print(f"Live model metrics: {json.dumps(live_metrics)} | latency={live_latency_ms:.4f}ms")

    stored = metadata.get("test_metrics", {})
    report_matches = bool(stored) and all(
        live_metrics.get(k) == stored.get(k)
        for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "false_positive_rate")
    ) and live_metrics["confusion_matrix"] == stored.get("confusion_matrix")
    print("Recorded training report matches:", report_matches)

    if args.runtime:
        metrics = evaluate_runtime(frame.iloc[test_indices]["text"], test_labels, runtime_threshold, warn_threshold)
        print(f"Runtime holdout (rules + ML, no chat history): {json.dumps(metrics)}")

    if metadata.get("cv_5fold_summary"):
        cv = metadata["cv_5fold_summary"]
        print(
            f"5-fold CV summary: AUC={cv['roc_auc_mean']:.4f}±{cv['roc_auc_std']:.4f} | "
            f"PR={cv['pr_auc_mean']:.4f}±{cv['pr_auc_std']:.4f} | "
            f"Brier={cv['brier_mean']:.4f}±{cv['brier_std']:.4f}"
        )

    if metadata.get("subtype_classifier", {}).get("enabled"):
        sc = metadata["subtype_classifier"]
        print(
            f"Subtype classifier ({len(sc['classes'])} classes): "
            f"Acc={sc['accuracy']:.4f} | MacroF1={sc['macro_f1']:.4f} | WeightedF1={sc['weighted_f1']:.4f}"
        )

    print("\nHeld-out metrics by dataset source:")
    for src, sm in by_source.items():
        print(
            f"  {src:<10} (n={sm['count']:>5}, safe={sm['safe_count']:>4}, aggr={sm['aggressive_count']:>5}) "
            f"| Acc={sm['accuracy']:.4f} | Prec={sm['precision']:.4f} | Rec={sm['recall']:.4f} "
            f"| F1={sm['f1']:.4f} | AUC={sm['roc_auc']:.4f} | ECE={sm['ece']:.4f} | FPR={sm['false_positive_rate']:.4f}"
        )

    print("\nHeld-out metrics by message length:")
    for bname, lm in by_length.items():
        print(
            f"  {bname:<13} (n={lm['count']:>5}, safe={lm['safe_count']:>4}, aggr={lm['aggressive_count']:>5}) "
            f"| Rec={lm['recall']:.4f} | FPR={lm['false_positive_rate']:.4f} | F1={lm['f1']:.4f}"
        )

    if not args.no_plots:
        generate_plots(metadata, live_metrics, live_latency_ms, test_labels, live_probabilities, calibrated_threshold)

    print(f"\nRunning end-to-end test suite (threshold={runtime_threshold:.4f}, Config={Config.AGGRESSION_THRESHOLD:.4f}):")
    failures = 0
    stage_counts = {"keyword": 0, "direct_abuse": 0, "ml": 0}
    stage_labels = {
        "keyword": "Stage1:keyword",
        "direct_abuse": "Stage1.5:direct",
        "ml": "Stage2:ml",
    }
    for case_id, category, text, expected_block, expected_stage in TEST_SUITE:
        result = predict_aggression(text, threshold=runtime_threshold, warn_threshold=warn_threshold)
        cleaned = preprocess_for_ml(text)
        prob = float(aggressive_probabilities(live_model, live_vectorizer.transform([cleaned]))[0])
        actual_stage = result.get("method", "unknown")
        if actual_stage in stage_counts:
            stage_counts[actual_stage] += 1
        stage_label = stage_labels.get(actual_stage, actual_stage)
        exp_stage_label = stage_labels.get(expected_stage, expected_stage)
        passed = (bool(result["blocked"]) == expected_block) and (actual_stage == expected_stage)
        failures += int(not passed)
        status = "PASS" if passed else "FAIL"
        print(
            f"  [{status}] ({category:<15}) {case_id:<24} | exp={'block' if expected_block else 'allow':<5}/{exp_stage_label:<15} "
            f"| got={result.get('action','-'):<5}/{stage_label:<15} | sev={result.get('severity','-'):<8} "
            f"| cat={result.get('category', '-'):<18} | p={prob:.4f}"
        )
    print(
        f"Routing summary: Stage1:keyword={stage_counts['keyword']}, "
        f"Stage1.5:direct={stage_counts['direct_abuse']}, "
        f"Stage2:ml={stage_counts['ml']}"
    )
    print(f"Test suite summary: {len(TEST_SUITE) - failures}/{len(TEST_SUITE)} passed")
    if failures or not report_matches:
        sys.exit(1)


def generate_plots(metadata, live_metrics, live_latency_ms, test_labels, live_probabilities, calibrated_threshold):
    benchmark_path = MODEL_DIR / "benchmark_results.json"
    if benchmark_path.exists():
        benchmark_data = json.loads(benchmark_path.read_text(encoding="utf-8"))
        models_table = benchmark_data.get("models", [])
    else:
        models_table = [
            {
                "model_key": metadata.get("model_key", "live_model"),
                "model_name": metadata.get("model_name", "LiveModel"),
                **{
                    k: live_metrics[k]
                    for k in (
                        "threshold",
                        "accuracy",
                        "precision",
                        "recall",
                        "f1",
                        "roc_auc",
                        "pr_auc",
                        "brier_score",
                        "false_positive_rate",
                        "confusion_matrix",
                    )
                },
                "avg_inference_latency_ms": live_latency_ms,
                "is_selected": True,
            }
        ]
        benchmark_data = {
            "generated_at": metadata.get("training_date"),
            "selected_model_name": metadata.get("model_name"),
            "models": models_table,
        }

    for row in models_table:
        if row.get("is_selected"):
            row["avg_inference_latency_ms"] = live_latency_ms
    benchmark_path.write_text(json.dumps(benchmark_data, indent=2) + "\n", encoding="utf-8")

    print_benchmark_table(models_table)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix_plot(
        np.array(live_metrics["confusion_matrix"]),
        metadata.get("model_name", "Live Model"),
        calibrated_threshold,
        PLOTS_DIR / "confusion_matrix.png",
    )

    curves_npz = MODEL_DIR / "benchmark_curves.npz"
    roc_curves = []
    pr_curves = []
    if curves_npz.exists():
        cached = np.load(curves_npz)
        cached_labels = cached["test_labels"]
        for row in models_table:
            arr_name = f"probs_{row['model_key']}"
            if arr_name in cached:
                probs = cached[arr_name]
                roc_curves.append((row["model_name"], cached_labels, probs, bool(row.get("is_selected"))))
                pr_curves.append(
                    (row["model_name"], cached_labels, probs, float(row["threshold"]), bool(row.get("is_selected")))
                )
    if not roc_curves:
        roc_curves.append((metadata.get("model_name", "Live Model"), test_labels, live_probabilities, True))
        pr_curves.append(
            (metadata.get("model_name", "Live Model"), test_labels, live_probabilities, calibrated_threshold, True)
        )

    save_roc_curve_plot(roc_curves, PLOTS_DIR / "roc_curve.png")
    save_precision_recall_curve_plot(pr_curves, PLOTS_DIR / "precision_recall_curve.png")
    save_model_comparison_plot(models_table, PLOTS_DIR / "model_comparison.png")
    print(f"\nSaved plots in {PLOTS_DIR}:")
    for plot_name in ("confusion_matrix.png", "roc_curve.png", "precision_recall_curve.png", "model_comparison.png"):
        print(f"  - {PLOTS_DIR / plot_name}")


if __name__ == "__main__":
    main()
