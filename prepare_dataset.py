"""Rebuild datasets/cleaned_dataset.csv cleanly from the raw source datasets.

Fixes the severe label-corruption bugs found in the legacy merged_dataset.csv /
cleaned_dataset.csv pipeline:
  1. dataset1 (cyberbullying-and-harrasment): normalizes misspelled 'Not-Bullying'
     labels ('Not-Bulllying', 'Not-Bulying', 'Not -Bullying', etc.) instead of
     flipping them to label 1 (previously ~3,494 safe rows were mislabeled).
  2. dataset2 (cyberbullying-classification): drops the noisy 'other_cyberbullying'
     class (which contains non-abusive tech tweets and 1,456 exact duplicates of
     'not_cyberbullying').
  3. dataset3 (cyberbullying-tweets): excluded by default because its keyword-based
     labels are noisy in both classes (e.g., jokes/compliments labeled 1 and profanity
     labeled 0). Pass --include-dataset3 to include it with its TRUE 0/1 labels
     (fixing the previous 5,520 flipped safe rows).
  4. dataset4 (hate-speech-and-offensive-language): unescapes 6,633 HTML entities,
     strips Twitter RT prefixes, and optionally enforces >=66% annotator agreement.

Outputs:
  - datasets/cleaned_dataset.csv (columns: text, label, source, subtype)
  - datasets/dataset_report.json (source counts, drop reasons, class balance)
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from text_preprocessing import dedup_key


ROOT = Path(__file__).resolve().parent
DATASETS_DIR = ROOT / "datasets"
DEFAULT_OUTPUT = DATASETS_DIR / "cleaned_dataset.csv"
DEFAULT_REPORT = DATASETS_DIR / "dataset_report.json"

DATASET1_PATH = DATASETS_DIR / "cyberbullying-and-harrasment" / "dataset1.csv"
DATASET2_PATH = DATASETS_DIR / "cyberbullying-classification" / "dataset2.csv"
DATASET3_PATH = DATASETS_DIR / "cyberbullying-tweets" / "dataset3.csv"
DATASET4_PATH = DATASETS_DIR / "hate-speech-and-offensive-language-dataset" / "dataset4.csv"

_RETWEET_RE = re.compile(r"(?i)^[!.\s]*rt\s+@\w+:?\s*")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_WHITESPACE_RE = re.compile(r"\s+")

_D1_SUBTYPE_MAP = {
    "sexual": "sexual",
    "saxual": "sexual",
    "troll": "troll",
    "political": "political",
    "vocational": "vocational",
    "vocation": "vocational",
    "religion": "religion",
    "religon": "religion",
    "religious": "religion",
    "ethnicity": "ethnicity",
    "ethnically": "ethnicity",
    "racism": "ethnicity",
    "threat": "threat",
    "threats": "threat",
}


def clean_raw_text(text: str) -> str:
    """Keep human-readable text while stripping HTML entities, leading RT prefixes, and URLs."""
    value = html.unescape(str(text or "")).replace("\xa0", " ")
    value = _RETWEET_RE.sub("", value)
    value = _URL_RE.sub(" ", value)
    value = _WHITESPACE_RE.sub(" ", value).strip().strip('"').strip()
    return value


def load_dataset1(path: Path, stats: dict) -> list[dict]:
    records: list[dict] = []
    counts = Counter()
    dropped = Counter()
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            counts["raw"] += 1
            raw_label = (row.get("Label") or "").strip().lower()
            if not raw_label:
                dropped["empty_label"] += 1
                continue
            if "not" in raw_label:
                label = 0
                subtype = "safe"
            elif "bull" in raw_label:
                label = 1
                raw_type = (row.get("Types") or "").strip().lower()
                subtype = _D1_SUBTYPE_MAP.get(raw_type, raw_type or "cyberbullying")
            else:
                dropped["unknown_label"] += 1
                continue

            text = clean_raw_text(row.get("Text") or "")
            if not text:
                dropped["empty_text"] += 1
                continue
            records.append({"text": text, "label": label, "source": "dataset1", "subtype": subtype})
            counts[f"label_{label}"] += 1

    stats["dataset1"] = {"counts": dict(counts), "dropped": dict(dropped)}
    return records


def load_dataset2(path: Path, stats: dict, include_other: bool = False) -> list[dict]:
    records: list[dict] = []
    counts = Counter()
    dropped = Counter()
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            counts["raw"] += 1
            cb_type = (row.get("cyberbullying_type") or "").strip().lower()
            if cb_type == "not_cyberbullying":
                label = 0
                subtype = "safe"
            elif cb_type == "other_cyberbullying":
                if not include_other:
                    dropped["other_cyberbullying_excluded"] += 1
                    continue
                label = 1
                subtype = "other_cyberbullying"
            elif cb_type in {"religion", "age", "gender", "ethnicity"}:
                label = 1
                subtype = cb_type
            else:
                dropped["unknown_label"] += 1
                continue

            text = clean_raw_text(row.get("tweet_text") or "")
            # Strip My Kitchen Rules TV-show hashtag artifact specific to dataset2.
            text = re.sub(r"(?i)(?:^|\s)#?mkr(?=\s|$|[.,!?;:])", " ", text)
            text = _WHITESPACE_RE.sub(" ", text).strip()
            if not text:
                dropped["empty_text"] += 1
                continue
            records.append({"text": text, "label": label, "source": "dataset2", "subtype": subtype})
            counts[f"label_{label}"] += 1

    stats["dataset2"] = {"counts": dict(counts), "dropped": dict(dropped)}
    return records


def load_dataset3(path: Path, stats: dict) -> list[dict]:
    records: list[dict] = []
    counts = Counter()
    dropped = Counter()
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            counts["raw"] += 1
            raw_label = (row.get("CB_Label") or "").strip()
            if raw_label not in {"0", "1"}:
                dropped["invalid_label"] += 1
                continue
            label = int(raw_label)
            text = clean_raw_text(row.get("Text") or "")
            if not text:
                dropped["empty_text"] += 1
                continue
            records.append(
                {
                    "text": text,
                    "label": label,
                    "source": "dataset3",
                    "subtype": "safe" if label == 0 else "cyberbullying_tweet",
                }
            )
            counts[f"label_{label}"] += 1

    stats["dataset3"] = {"counts": dict(counts), "dropped": dict(dropped)}
    return records


def load_dataset4(
    path: Path,
    stats: dict,
    min_agreement: float = 0.66,
    drop_offensive_slang: bool = False,
) -> list[dict]:
    records: list[dict] = []
    counts = Counter()
    dropped = Counter()
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            counts["raw"] += 1
            cls = (row.get("class") or "").strip()
            if cls not in {"0", "1", "2"}:
                dropped["invalid_label"] += 1
                continue

            if cls == "1" and drop_offensive_slang:
                dropped["offensive_language_excluded"] += 1
                continue

            try:
                total_votes = max(1, int(row.get("count") or 1))
                col = {"0": "hate_speech", "1": "offensive_language", "2": "neither"}[cls]
                winning_votes = int(row.get(col) or 0)
                agreement = winning_votes / total_votes
            except ValueError:
                agreement = 1.0

            if agreement < min_agreement:
                dropped["low_annotator_agreement"] += 1
                continue

            if cls == "2":
                label = 0
                subtype = "safe"
            elif cls == "0":
                label = 1
                subtype = "hate_speech"
            else:
                label = 1
                subtype = "offensive_language"

            text = clean_raw_text(row.get("tweet") or "")
            if not text:
                dropped["empty_text"] += 1
                continue
            records.append({"text": text, "label": label, "source": "dataset4", "subtype": subtype})
            counts[f"label_{label}"] += 1

    stats["dataset4"] = {"counts": dict(counts), "dropped": dict(dropped)}
    return records


def build_clean_dataset(
    include_dataset2_other: bool = False,
    include_dataset3: bool = False,
    drop_dataset4_offensive: bool = False,
    min_d4_agreement: float = 0.66,
    min_key_len: int = 2,
) -> tuple[list[dict], dict]:
    stats: dict = {}
    all_records: list[dict] = []

    # Priority order: higher-trust / cleaner sources first when deduplicating.
    all_records.extend(load_dataset1(DATASET1_PATH, stats))
    all_records.extend(load_dataset2(DATASET2_PATH, stats, include_other=include_dataset2_other))
    all_records.extend(
        load_dataset4(
            DATASET4_PATH,
            stats,
            min_agreement=min_d4_agreement,
            drop_offensive_slang=drop_dataset4_offensive,
        )
    )
    if include_dataset3:
        all_records.extend(load_dataset3(DATASET3_PATH, stats))

    # Build canonical dedup keys using the exact shared preprocessing pipeline.
    labels_by_key: dict[str, set[int]] = defaultdict(set)
    keyed: list[tuple[str, dict]] = []
    too_short = 0
    for rec in all_records:
        key = dedup_key(rec["text"])
        if len(key) < min_key_len:
            too_short += 1
            continue
        labels_by_key[key].add(rec["label"])
        keyed.append((key, rec))

    conflicting_keys = {k for k, vals in labels_by_key.items() if len(vals) > 1}
    seen_keys: set[str] = set()
    cleaned: list[dict] = []
    dropped_conflicts = 0
    dropped_dups = 0

    for key, rec in keyed:
        if key in conflicting_keys:
            dropped_conflicts += 1
            continue
        if key in seen_keys:
            dropped_dups += 1
            continue
        seen_keys.add(key)
        cleaned.append(rec)

    class_counts = Counter(str(r["label"]) for r in cleaned)
    source_counts = Counter(r["source"] for r in cleaned)
    source_class_counts = Counter(f"{r['source']}:{r['label']}" for r in cleaned)
    subtype_counts = Counter(r["subtype"] for r in cleaned)
    lengths_by_label = {
        str(lbl): round(
            sum(len(r["text"]) for r in cleaned if r["label"] == lbl)
            / max(1, sum(1 for r in cleaned if r["label"] == lbl)),
            1,
        )
        for lbl in (0, 1)
    }

    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "options": {
            "include_dataset2_other": include_dataset2_other,
            "include_dataset3": include_dataset3,
            "drop_dataset4_offensive": drop_dataset4_offensive,
            "min_d4_agreement": min_d4_agreement,
            "min_key_len": min_key_len,
        },
        "source_stats": stats,
        "total_input_records": len(all_records),
        "dropped_too_short": too_short,
        "dropped_conflicting_rows": dropped_conflicts,
        "dropped_conflicting_unique_keys": len(conflicting_keys),
        "dropped_duplicate_rows": dropped_dups,
        "final_rows": len(cleaned),
        "class_counts": dict(sorted(class_counts.items())),
        "imbalance_ratio_1_to_0": round(
            class_counts.get("1", 0) / max(1, class_counts.get("0", 1)), 3
        ),
        "source_counts": dict(sorted(source_counts.items())),
        "source_class_counts": dict(sorted(source_class_counts.items())),
        "subtype_counts": dict(subtype_counts.most_common()),
        "avg_text_length_chars": lengths_by_label,
    }
    return cleaned, report


def write_outputs(records: list[dict], report: dict, output_path: Path, report_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label", "source", "subtype"])
        writer.writeheader()
        writer.writerows(records)

    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--include-dataset2-other", action="store_true")
    parser.add_argument("--include-dataset3", action="store_true")
    parser.add_argument("--drop-dataset4-offensive", action="store_true")
    parser.add_argument("--min-d4-agreement", type=float, default=0.66)
    args = parser.parse_args()

    records, report = build_clean_dataset(
        include_dataset2_other=args.include_dataset2_other,
        include_dataset3=args.include_dataset3,
        drop_dataset4_offensive=args.drop_dataset4_offensive,
        min_d4_agreement=args.min_d4_agreement,
    )
    write_outputs(records, report, args.output, args.report)

    print(f"Wrote {len(records):,} clean rows to {args.output}")
    print(f"Class counts: {report['class_counts']} (ratio 1:0 = {report['imbalance_ratio_1_to_0']})")
    print(f"Source x class: {report['source_class_counts']}")
    print(
        f"Dropped: short={report['dropped_too_short']}, "
        f"conflicts={report['dropped_conflicting_rows']} ({report['dropped_conflicting_unique_keys']} keys), "
        f"dups={report['dropped_duplicate_rows']}"
    )
    print(f"Avg text length (chars): {report['avg_text_length_chars']}")
    print(f"Saved report to {args.report}")


if __name__ == "__main__":
    main()
