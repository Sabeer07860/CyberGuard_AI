"""Reproducible diagnostics for CyberGuard's Indian chat coverage. No training or network access."""
import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.model_selection import train_test_split

from detection_engine import ML_THRESHOLD, WARN_THRESHOLD, load_models, predict_aggression
from text_preprocessing import preprocess_for_ml
from train_model import (
    DATA_FILE, HARD_NEGATIVE_SAFE_EXAMPLES, HARD_POSITIVE_ABUSE_EXAMPLES,
    MODEL_DIR, RANDOM_STATE, TEST_SIZE, aggressive_probabilities, load_data_frame,
)

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "tests" / "fixtures"
CHAT = FIXTURES / "india_chat.jsonl"
MHC = FIXTURES / "hatecheck_cases_final_hindi.csv"
MHC_SHA = "ffebc31db02d59f603ac9728aa9b63d7db46de2cdc4c54468aabab82e5d8bd40"
NATIVE = {"Hindi", "Telugu", "Tamil", "Kannada", "Malayalam", "Marathi", "Bengali",
          "Gujarati", "Punjabi", "Urdu", "Odia", "Assamese"}


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases():
    """Use each published case ID once, including any repeated texts."""
    if fingerprint(MHC) != MHC_SHA:
        raise ValueError("The pinned Hindi benchmark has changed. See tests/fixtures/README.md.")
    with CHAT.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            yield {**row, "suite": "Chat", "gold": row["expected"], "target": ""}
    with MHC.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            gold = row["label_gold"]
            yield {
                "id": row["mhc_case_id"], "suite": "HateCheck", "group": "Romanized Hindi",
                "scenario": row["functionality"], "target": row["target_ident"], "gold": gold,
                "expected": {"hateful": "BLOCK", "non-hateful": "DELIVER"}[gold],
                "history": [], "text": row["test_case"],
            }


def training_keys(metadata):
    """Reconstruct final training keys for leakage diagnostics, without fitting."""
    data = load_data_frame(DATA_FILE)
    if len(data) != metadata["dataset_size"] or metadata["random_state"] != RANDOM_STATE:
        raise ValueError("Check the training dataset and random seed against model_metadata.json.")
    train, _ = train_test_split(np.arange(len(data)), test_size=TEST_SIZE,
                                random_state=RANDOM_STATE, stratify=data.label)
    keys = set(data.iloc[train]["_key"])
    keys.update(preprocess_for_ml(t) for t in HARD_NEGATIVE_SAFE_EXAMPLES + HARD_POSITIVE_ABUSE_EXAMPLES)
    if len(keys) != metadata["train_size"]:
        raise ValueError("Training keys do not match the recorded training size.")
    return keys


def replay(row):
    """Independent same-sender conversation. Score the final turn only."""
    history, prior = [], []
    for text in row["history"]:
        result = predict_aggression(text, recent_messages=history[-3:])
        prior.append(result["action"])
        history.append({"text": "" if result["blocked"] else text, "blocked": result["blocked"]})
    result = predict_aggression(row["text"], recent_messages=history[-3:])
    if result["action"] not in {"BLOCK", "WARN", "ALLOW"} or result["blocked"] != (result["action"] == "BLOCK"):
        raise ValueError(f"Inconsistent detector response for {row['id']}")
    return prior, result


def evaluate(rows, keys, classifier_threshold):
    model, vectorizer, _ = load_models()
    cleaned = [preprocess_for_ml(row["text"]) for row in rows]
    # Follow the exact empty-key fallback used by live inference.
    matrix = vectorizer.transform([t or row["text"].lower() for t, row in zip(cleaned, rows, strict=True)])
    probabilities = aggressive_probabilities(model, matrix)
    counts = matrix.getnnz(axis=1)
    for row, key, probability, count in zip(rows, cleaned, probabilities, counts, strict=True):
        prior, result = replay(row)
        action = result["action"]
        if "raw_ml_probability" in result and not np.isclose(probability, result["raw_ml_probability"], atol=1e-6):
            raise ValueError(f"Batch and live scores differ for {row['id']}")
        block = row["expected"] == "BLOCK"
        ml_block = bool(probability >= classifier_threshold)
        yield {
            **row, "history": " → ".join(row["history"]), "prior_actions": " → ".join(prior),
            "action": action, "method": result["method"], "category": result["category"],
            "outcome": ("Correct" if block == result["blocked"] else "Missed" if block else "Extra block"),
            "classifier_risk": round(float(probability), 6), "classifier_block": ml_block,
            "classifier_correct": ml_block == block, "normalized": key, "features": int(count),
            "training_key_match": key in keys if key else None,
        }


def metrics(rows, classifier=False):
    positive = [r["expected"] == "BLOCK" for r in rows]
    predictions = [r["classifier_block"] if classifier else r["action"] == "BLOCK" for r in rows]
    counts = Counter(zip(positive, predictions))
    tp, tn = counts[True, True], counts[False, False]
    fp, fn = counts[False, True], counts[True, False]

    def ratio(a, b):
        return round(a / b, 6) if b else None

    return dict(n=len(rows), tp=tp, tn=tn, fp=fp, fn=fn, accuracy=ratio(tp + tn, len(rows)),
                recall=ratio(tp, tp + fn), precision=ratio(tp, tp + fp), fpr=ratio(fp, fp + tn),
                f1=ratio(2 * tp, 2 * tp + fp + fn))


def summary(rows):
    return {
        "policy": metrics(rows), "classifier": metrics(rows, classifier=True),
        "warnings": sum(r["action"] == "WARN" for r in rows),
        "empty_normalized": sum(not r["normalized"] for r in rows),
        "zero_features": sum(r["features"] == 0 for r in rows),
        "training_key_matches": sum(r["training_key_match"] is True for r in rows),
    }


def probe(messages):
    """Print one new conversation with no persistence or database setup."""
    history = []
    for i, text in enumerate(messages, 1):
        if not text.strip() or len(text.strip()) > 2000:
            raise ValueError("Each message must contain 1 to 2,000 characters after trimming.")
        text = text.strip()
        result = predict_aggression(text, recent_messages=history[-3:])
        history.append({"text": "" if result["blocked"] else text, "blocked": result["blocked"]})
        print(f"Turn {i}  {result['action']}  {result['method']}  {result['category']}")
        print(result["explanation"])
        if not preprocess_for_ml(text):
            print("No normalized text. Inspect language coverage before trusting this decision.")


def run(output):
    metadata = json.loads((MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    inputs = list(cases())
    if len({r["id"] for r in inputs}) != len(inputs):
        raise ValueError("Duplicate case IDs")
    print("Checking for normalized final turns shared with training data...")
    keys = training_keys(metadata)
    print(f"Evaluating {len(inputs):,} cases with block={ML_THRESHOLD} and warn={WARN_THRESHOLD}...")
    results = list(evaluate(inputs, keys, metadata["threshold"]))
    chat = [r for r in results if r["suite"] == "Chat"]
    external = [r for r in results if r["suite"] == "HateCheck"]
    groups = {"Chat": chat, "Native scripts": [r for r in chat if r["group"] in NATIVE],
              "HateCheck": external}
    groups.update({group: [r for r in chat if r["group"] == group] for group in dict.fromkeys(r["group"] for r in chat)})
    tracked = [CHAT, MHC, DATA_FILE, ROOT / "detection_engine.py", ROOT / "text_preprocessing.py",
               ROOT / "config.py", ROOT / "train_model.py", ROOT / "subtype_detector.py", ROOT / "evaluate_india.py",
               MODEL_DIR / "model_metadata.json", MODEL_DIR / "model.pkl",
               MODEL_DIR / "vectorizer.pkl", MODEL_DIR / "category_model.pkl"]
    report = {
        "model": metadata["model_name"], "python": platform.python_version(),
        "sklearn": sklearn.__version__, "block": ML_THRESHOLD, "warn": WARN_THRESHOLD,
        "classifier_threshold": metadata["threshold"],
        "sha256": {p.relative_to(ROOT).as_posix(): fingerprint(p) for p in tracked},
        "groups": {k: summary(v) for k, v in groups.items()},
        "hatecheck_functions": {f: summary([r for r in external if r["scenario"] == f])
                                for f in sorted({r["scenario"] for r in external})},
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "decisions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    template = ROOT / "tests" / "india_report.html"
    payload = json.dumps({"report": report, "rows": results}, ensure_ascii=False).replace("<", "\\u003c")
    page = template.read_text(encoding="utf-8").replace("__TEST_DATA__", payload)
    (output / "report.html").write_text(page, encoding="utf-8")
    for group, stats in report["groups"].items():
        m = stats["policy"]
        print(f"{group:20s} {m['tp']+m['tn']:4}/{m['n']:<4} correct | {m['fn']:4} missed | "
              f"{m['fp']:4} extra blocks | {stats['zero_features']:4} zero-feature inputs")
    print(f"Reports in {output}. Review missed and extra blocks even when the evaluation completes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "india_results")
    parser.add_argument("--probe", nargs="+", metavar="MESSAGE",
                        help="Check your own messages as consecutive turns instead of running the suite.")
    args = parser.parse_args()
    if args.probe:
        probe(args.probe)
    else:
        run(args.out)
