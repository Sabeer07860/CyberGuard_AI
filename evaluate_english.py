"""Evaluate a local copy of the original English HateCheck suite, without fitting."""
import argparse
import csv
import json
from pathlib import Path

from evaluate_india import (
    ML_THRESHOLD, MODEL_DIR, WARN_THRESHOLD, evaluate, fingerprint, summary, training_keys,
)

HATECHECK_SHA = "ecf0dc1e93fccc90b6f880e632b19e635c0f0a68b3157915a9e20b6938f121cf"


def english_cases(path):
    if fingerprint(path) != HATECHECK_SHA:
        raise ValueError("Expected the original English HateCheck test_suite_cases.csv")
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            label = row["label_gold"]
            yield {
                "id": row["case_id"], "scenario": row["functionality"],
                "expected": {"hateful": "BLOCK", "non-hateful": "DELIVER"}[label],
                "text": row["test_case"], "history": [],
            }


def run(path):
    data = list(english_cases(path))
    metadata = json.loads((MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    rows = list(evaluate(data, training_keys(metadata), metadata["threshold"]))
    return {
        "dataset": "English HateCheck (Röttger et al., 2021)",
        "sha256": HATECHECK_SHA, "model": metadata["model_name"],
        "block": ML_THRESHOLD, "warn": WARN_THRESHOLD,
        "all": summary(rows),
        "excluding_training_matches": summary([r for r in rows if not r["training_key_match"]]),
        "by_function": {
            name: summary([r for r in rows if r["scenario"] == name])
            for name in sorted({r["scenario"] for r in rows})
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Path to English HateCheck test_suite_cases.csv")
    print(json.dumps(run(parser.parse_args().path), indent=2, ensure_ascii=False))
