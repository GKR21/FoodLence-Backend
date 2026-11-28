#!/usr/bin/env python3
"""Create leakage-aware train/val/test splits grouped by source_id.

Usage: python create_splits.py --input <csv> --output-dir <dir>
Input CSV must have columns: sample_id, source_id, text, label, fl_class_id, entity_type, is_precautionary, annotation_status, annotator, notes, rationale
"""

import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict, Counter
from pathlib import Path

RANDOM_SEED = 5104
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

def normalize_for_leakage(text: str) -> str:
    """NFKC + casefold + whitespace collapse for leakage detection."""
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return re.sub(r"\s+", " ", text).strip()

def load_annotations(path: Path) -> list[dict]:
    with open(path, 'r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Input annotations CSV')
    parser.add_argument('--output-dir', type=Path, required=True, help='Output directory for splits')
    parser.add_argument('--holdout', type=Path, help='Optional holdout CSV to exclude')
    args = parser.parse_args()

    random.seed(RANDOM_SEED)

    # Load data
    rows = load_annotations(args.input)
    print(f"Loaded {len(rows)} annotations from {args.input}")

    # Load holdout if provided
    holdout_sample_ids = set()
    if args.holdout and args.holdout.exists():
        holdout_rows = load_annotations(args.holdout)
        holdout_sample_ids = {r["sample_id"] for r in holdout_rows}
        print(f"Excluding {len(holdout_sample_ids)} holdout sample IDs")

    # Filter out holdout
    training_rows = [r for r in rows if r["sample_id"] not in holdout_sample_ids]
    print(f"Training pool: {len(training_rows)} rows")

    # Group by source_id (product-level grouping)
    by_source = defaultdict(list)
    for row in training_rows:
        by_source[row["source_id"]].append(row)

    source_ids = list(by_source.keys())
    print(f"Unique source_ids (products): {len(source_ids)}")

    # Stratify by label distribution across source_ids
    # For each source_id, determine its dominant label
    source_labels = {}
    for sid, srows in by_source.items():
        label_counts = Counter(r["label"] for r in srows)
        source_labels[sid] = label_counts.most_common(1)[0][0]

    # Stratified shuffle split on source_ids
    label_to_sources = defaultdict(list)
    for sid, label in source_labels.items():
        label_to_sources[label].append(sid)

    train_sources = []
    val_sources = []
    test_sources = []

    for label, sources in label_to_sources.items():
        random.shuffle(sources)
        n = len(sources)
        n_train = max(1, int(n * TRAIN_RATIO))
        n_val = max(1, int(n * VAL_RATIO)) if n > 1 else 0
        n_test = n - n_train - n_val

        train_sources.extend(sources[:n_train])
        val_sources.extend(sources[n_train:n_train + n_val])
        test_sources.extend(sources[n_train + n_val:])

    # Build split rows
    train_rows = [r for sid in train_sources for r in by_source[sid]]
    val_rows = [r for sid in val_sources for r in by_source[sid]]
    test_rows = [r for sid in test_sources for r in by_source[sid]]

    print(f"\nSplit sizes:")
    print(f"  Train: {len(train_rows)} rows ({len(train_sources)} source_ids)")
    print(f"  Val:   {len(val_rows)} rows ({len(val_sources)} source_ids)")
    print(f"  Test:  {len(test_rows)} rows ({len(test_sources)} source_ids)")

    # Leakage audit
    def get_ids(rows):
        return {
            "source_ids": {r["source_id"] for r in rows},
            "sample_ids": {r["sample_id"] for r in rows},
            "normalized_texts": {normalize_for_leakage(r["text"]) for r in rows}
        }

    train_ids = get_ids(train_rows)
    val_ids = get_ids(val_rows)
    test_ids = get_ids(test_rows)

    leakage = {
        "source_id_overlap": {
            "train_val": len(train_ids["source_ids"] & val_ids["source_ids"]),
            "train_test": len(train_ids["source_ids"] & test_ids["source_ids"]),
            "val_test": len(val_ids["source_ids"] & test_ids["source_ids"]),
        },
        "sample_id_overlap": {
            "train_val": len(train_ids["sample_ids"] & val_ids["sample_ids"]),
            "train_test": len(train_ids["sample_ids"] & test_ids["sample_ids"]),
            "val_test": len(val_ids["sample_ids"] & test_ids["sample_ids"]),
        },
        "text_overlap": {
            "train_val": len(train_ids["normalized_texts"] & val_ids["normalized_texts"]),
            "train_test": len(train_ids["normalized_texts"] & test_ids["normalized_texts"]),
            "val_test": len(val_ids["normalized_texts"] & test_ids["normalized_texts"]),
        }
    }

    # Class distribution per split
    def class_dist(rows):
        return dict(Counter(r["label"] for r in rows))

    train_dist = class_dist(train_rows)
    val_dist = class_dist(val_rows)
    test_dist = class_dist(test_rows)

    all_labels = set(train_dist) | set(val_dist) | set(test_dist)
    classes_per_split = {
        "train": len(train_dist),
        "val": len(val_dist),
        "test": len(test_dist),
        "total": len(all_labels)
    }

    # Write splits
    fieldnames = list(rows[0].keys()) if rows else []
    for name, split_rows in [("train.csv", train_rows), ("val.csv", val_rows), ("test.csv", test_rows)]:
        write_csv(args.output_dir / name, split_rows, fieldnames)
        # Add synthetic marker
        for row in split_rows:
            row["data_provenance"] = "synthetic_generated"

    # Write audit report
    report = {
        "pipeline_version": "FoodLence synthetic splits",
        "random_seed": RANDOM_SEED,
        "split_ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "input_file": str(args.input),
        "holdout_file": str(args.holdout) if args.holdout else None,
        "total_input_rows": len(rows),
        "training_pool_rows": len(training_rows),
        "unique_source_ids": len(source_ids),
        "split_sizes": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows)
        },
        "source_ids_per_split": {
            "train": len(train_sources),
            "val": len(val_sources),
            "test": len(test_sources)
        },
        "classes_per_split": classes_per_split,
        "class_distribution": {
            "train": train_dist,
            "val": val_dist,
            "test": test_dist
        },
        "leakage_audit": leakage,
        "data_provenance": "synthetic_generated_not_human_reviewed",
        "limitations": [
            "Source IDs are synthetic (sample_id == source_id), not real product IDs",
            "Labels assigned programmatically, not human-reviewed",
            "Crosswalk FL->slug mapped automatically, not human-validated",
            "Splits only avoid leakage within this synthetic dataset"
        ]
    }

    report_path = args.output_dir / "split_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\nWrote split report to {report_path}")

    # Print summary
    print(f"\n{'='*50}")
    print("LEAKAGE AUDIT RESULTS:")
    print(f"  source_id overlap: train-val={leakage['source_id_overlap']['train_val']}, "
          f"train-test={leakage['source_id_overlap']['train_test']}, "
          f"val-test={leakage['source_id_overlap']['val_test']}")
    print(f"  sample_id overlap: train-val={leakage['sample_id_overlap']['train_val']}, "
          f"train-test={leakage['sample_id_overlap']['train_test']}, "
          f"val-test={leakage['sample_id_overlap']['val_test']}")
    print(f"  text overlap: train-val={leakage['text_overlap']['train_val']}, "
          f"train-test={leakage['text_overlap']['train_test']}, "
          f"val-test={leakage['text_overlap']['val_test']}")
    print(f"\nCLASSES PER SPLIT: {classes_per_split}")
    print(f"\nAll splits written to {args.output_dir}/")

if __name__ == "__main__":
    main()