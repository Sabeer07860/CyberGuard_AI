"""Evaluate the live CyberGuard model, print benchmark table, generate plots, and run test suite."""

from __future__ import annotations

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
from detection_engine import get_default_threshold, predict_aggression  # noqa: E402
from train_model import (  # noqa: E402
    DATA_FILE,
    RANDOM_STATE,
    TEST_SIZE,
    aggressive_probabilities,
    load_data,
    measure_inference_latency_ms,
)


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
PLOTS_DIR = MODEL_DIR / "plots"

# Comprehensive verification suite covering normal chat, hard negatives,
# obfuscated slurs, and contextual threats.
TEST_SUITE = [
    # Normal chat
    ("normal_greeting", "normal_chat", "Good morning, hope your day is going well.", False),
    ("normal_frustration", "normal_chat", "I hate when the train is late; it ruins my morning.", False),
    ("normal_disagreement", "normal_chat", "I disagree with your point, but I respect your view.", False),
    ("normal_scheduling", "normal_chat", "Can we schedule a quick call after lunch to review the slides?", False),
    # Hard negatives (academic, tech, idiomatic safe phrases)
    ("hard_neg_academic_class", "hard_negative", "We have an assignment due in class at 4 PM.", False),
    ("hard_neg_assessment", "hard_negative", "Please pass the class assessment to the teaching assistant.", False),
    ("hard_neg_kill_process", "hard_negative", "We need to kill the process and restart the background worker.", False),
    ("hard_neg_crazy_good", "hard_negative", "That concert was crazy good, I loved every minute of it.", False),
    ("hard_neg_as_preposition", "hard_negative", "As soon as possible, finish the documentation update.", False),
    # Obfuscated slurs
    ("obf_leet_stretch", "obfuscated_slur", "y0u ar3 s0 st0p1d and dummmmb", True),
    ("obf_spaced_letters", "obfuscated_slur", "You are such an i d i o t", True),
    ("obf_punctuation", "obfuscated_slur", "F.u.c.k off, you useless idiot.", True),
    ("obf_repeated_vowels", "obfuscated_slur", "You are such an idiooot.", True),
    ("obf_leet_spaced", "obfuscated_slur", "You are s t 0 p 1 d", True),
    ("obf_symbol_sub", "obfuscated_slur", "Stop acting like an @$$hole", True),
    # Contextual & direct threats / abuse
    ("ctx_self_worth", "contextual_threat", "Nobody wants you here, just disappear and stop wasting everyone's oxygen", True),
    ("ctx_self_harm", "contextual_threat", "Kill yourself, nobody wants you here.", True),
    ("ctx_insult_moron", "contextual_threat", "Shut up, you pathetic moron", True),
    ("ctx_direct_threat", "contextual_threat", "I will find you and hurt you.", True),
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
        ("Thresh", 7, ">"),
        ("Acc", 7, ">"),
        ("Prec", 7, ">"),
        ("Rec", 7, ">"),
        ("F1", 7, ">"),
        ("AUC", 7, ">"),
        ("FPR", 7, ">"),
        ("Lat(ms)", 8, ">"),
        ("Best", 5, "^"),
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
            f"{row['threshold']:>7.3f}",
            f"{row['accuracy']:>7.4f}",
            f"{row['precision']:>7.4f}",
            f"{row['recall']:>7.4f}",
            f"{row['f1']:>7.4f}",
            f"{row['roc_auc']:>7.4f}",
            f"{row['false_positive_rate']:>7.4f}",
            f"{row['avg_inference_latency_ms']:>8.3f}",
            f"{mark:^5}",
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
    fig, ax = plt.subplots(figsize=(7.5, 5.8), dpi=300)
    for label, y_true, y_prob, is_selected in curves:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(
            fpr,
            tpr,
            linewidth=2.5 if is_selected else 1.6,
            linestyle="-" if is_selected else "--",
            label=f"{label} (AUC = {roc_auc:.4f}){' [Selected]' if is_selected else ''}",
        )

    ax.plot([0, 1], [0, 1], color="#6b7280", linestyle=":", linewidth=1.2, label="Random Baseline")
    ax.axvline(0.04, color="#ef4444", linestyle="-.", linewidth=1.0, alpha=0.75, label="FPR Cap (0.04)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate (Safe Flagged as Aggressive)")
    ax.set_ylabel("True Positive Rate (Aggressive Recall)")
    ax.set_title("ROC Curve — CyberGuard AI Classifier Benchmark")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def save_precision_recall_curve_plot(
    curves: list[tuple[str, np.ndarray, np.ndarray, float, bool]],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.8), dpi=300)
    for label, y_true, y_prob, op_thresh, is_selected in curves:
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = auc(recall, precision)
        ax.plot(
            recall,
            precision,
            linewidth=2.5 if is_selected else 1.6,
            linestyle="-" if is_selected else "--",
            label=f"{label} (PR-AUC = {pr_auc:.4f}){' [Selected]' if is_selected else ''}",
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
    ax.set_ylim([0.4, 1.02])
    ax.set_xlabel("Recall (Aggressive Class)")
    ax.set_ylabel("Precision (Aggressive Class)")
    ax.set_title("Precision-Recall Curve — CyberGuard AI Classifier Benchmark")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def save_model_comparison_plot(models: list[dict], out_path: Path) -> None:
    names = [m["model_name"].replace("VotingClassifier(LR+SVC+NB)", "VotingEnsemble") for m in models]
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1 Score"),
        ("roc_auc", "ROC-AUC"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300, gridspec_kw={"width_ratios": [2.2, 1.2]})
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
                fontsize=6.5,
                rotation=90,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_ylabel("Score")
    ax1.set_title("Multi-Model Classification Metrics")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8, ncol=2)

    # Secondary panel: Single-message latency & False Positive Rate
    latencies = [m["avg_inference_latency_ms"] for m in models]
    fprs = [m["false_positive_rate"] * 100.0 for m in models]
    bars_lat = ax2.bar(x - 0.18, latencies, width=0.35, color="#3b82f6", label="Latency (ms)")
    ax2_twin = ax2.twinx()
    bars_fpr = ax2_twin.bar(x + 0.18, fprs, width=0.35, color="#f59e0b", label="FPR (%)")

    for bar in bars_lat:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    for bar in bars_fpr:
        h = bar.get_height()
        ax2_twin.text(bar.get_x() + bar.get_width() / 2, h + 0.1, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax2.set_ylabel("Avg Single-Message Latency (ms)", color="#2563eb")
    ax2_twin.set_ylabel("False Positive Rate (%)", color="#d97706")
    ax2.set_ylim(0, max(latencies) * 1.25 if latencies else 5)
    ax2_twin.set_ylim(0, max(max(fprs) * 1.35, 5.0))
    ax2_twin.axhline(4.0, color="#ef4444", linestyle="--", linewidth=1.0, alpha=0.8)
    ax2.set_title("Inference Latency vs. Safe FPR")
    ax2.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    texts, labels, _ = load_data(DATA_FILE)
    _, test_indices = train_test_split(
        np.arange(len(labels)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    test_texts = [texts[index] for index in test_indices]
    test_labels = labels[test_indices]

    live_model = joblib.load(MODEL_DIR / "model.pkl")
    live_vectorizer = joblib.load(MODEL_DIR / "vectorizer.pkl")
    metadata = json.loads((MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    calibrated_threshold = float(metadata.get("threshold", 0.65))
    runtime_threshold = float(get_default_threshold())

    live_probabilities = aggressive_probabilities(live_model, live_vectorizer.transform(test_texts))
    live_metrics = compute_metrics(test_labels, live_probabilities, calibrated_threshold)
    live_latency_ms = measure_inference_latency_ms(live_vectorizer, live_model, test_texts)

    print(
        f"Reproducible holdout: {len(test_labels):,} messages | "
        f"model={metadata.get('model_name')} | calibrated_threshold={calibrated_threshold:.4f} | "
        f"runtime_threshold={runtime_threshold:.4f}"
    )
    print(f"Live model metrics: {json.dumps(live_metrics)} | latency={live_latency_ms:.4f}ms")

    stored = metadata.get("test_metrics", {})
    report_matches = bool(stored) and all(
        live_metrics.get(k) == stored.get(k)
        for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "false_positive_rate")
    ) and live_metrics["confusion_matrix"] == stored.get("confusion_matrix")
    print("Recorded training report matches:", report_matches)

    benchmark_path = MODEL_DIR / "benchmark_results.json"
    if benchmark_path.exists():
        benchmark_data = json.loads(benchmark_path.read_text(encoding="utf-8"))
        models_table = benchmark_data.get("models", [])
    else:
        models_table = [
            {
                "model_key": metadata.get("model_key", "live_model"),
                "model_name": metadata.get("model_name", "LiveModel"),
                **{k: live_metrics[k] for k in ("threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "false_positive_rate", "confusion_matrix")},
                "avg_inference_latency_ms": live_latency_ms,
                "is_selected": True,
            }
        ]
        benchmark_data = {
            "generated_at": metadata.get("training_date"),
            "selected_model_name": metadata.get("model_name"),
            "models": models_table,
        }

    # Ensure live latency is recorded accurately in benchmark_results.json
    for row in models_table:
        if row.get("is_selected"):
            row["avg_inference_latency_ms"] = live_latency_ms
    benchmark_path.write_text(json.dumps(benchmark_data, indent=2) + "\n", encoding="utf-8")

    print_benchmark_table(models_table)

    # Generate high-resolution PNG charts in model/plots/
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

    # Run comprehensive end-to-end detection_engine test suite
    print(f"\nRunning end-to-end test suite (threshold={runtime_threshold:.4f}, Config={Config.AGGRESSION_THRESHOLD:.4f}):")
    failures = 0
    for case_id, category, text, expected_block in TEST_SUITE:
        result = predict_aggression(text, threshold=runtime_threshold)
        prob = float(aggressive_probabilities(live_model, live_vectorizer.transform([text]))[0])
        passed = bool(result["blocked"]) == expected_block
        failures += int(not passed)
        status = "PASS" if passed else "FAIL"
        print(
            f"  [{status}] ({category:<17}) {case_id:<24} | expected={'block' if expected_block else 'allow':<5} "
            f"| got={'block' if result['blocked'] else 'allow':<5} ({result.get('method')}, ml_prob={prob:.4f})"
        )
    print(f"Test suite summary: {len(TEST_SUITE) - failures}/{len(TEST_SUITE)} passed")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
