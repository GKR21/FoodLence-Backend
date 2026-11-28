#!/usr/bin/env python3
"""Run OCR-noise augmentation compatible with our reviewed annotations."""

import csv
import hashlib
import random
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).parent.parent

# Inputs - relative to project root
ANNOTATED_PATH = ROOT / "ml/data/annotated/ocr_ingredients.csv"
TEST_PATH = ROOT / "ml/data/test/ocr_ingredients.csv"
OUTPUT_PATH = ROOT / "ml/data/augmented/variants.csv"

RANDOM_SEED = 5104
MIN_VARIANTS = 3000
MAX_VARIANTS_PER_ANNOTATION = 200

random.seed(RANDOM_SEED)

# OCR noise operations
OCR_ERRORS = {
    "o": ["0", "q"], "i": ["1", "l"], "l": ["1", "i"], "s": ["5"],
    "b": ["8", "6"], "a": ["4", "@"], "e": ["3"], "g": ["9", "6"],
    "t": ["7"], "p": ["9", "q"], "q": ["9", "p"], "c": ["("],
}
DIGIT_CONFUSABLES = {"0": ["O"], "1": ["I", "l"], "2": ["Z"], "5": ["S"], "6": ["G"], "8": ["B"], "9": ["g"]}
UNICODE_CONFUSABLES = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у", "i": "і"}
NOISE_OPERATIONS = ["char_substitution", "space_insertion", "space_removal", "digit_swap", "mixed_case", "unicode_confusables"]

def normalize_for_leakage(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return re.sub(r"\s+", " ", text).strip()

def apply_char_substitution(text: str, randomizer: random.Random) -> str:
    result = []
    for char in text:
        choices = OCR_ERRORS.get(char.casefold(), [])
        if choices and randomizer.random() < 0.22:
            replacement = randomizer.choice(choices)
            result.append(replacement.upper() if char.isupper() else replacement)
        else:
            result.append(char)
    return "".join(result)

def add_random_spaces(text: str, randomizer: random.Random, density: float = 0.12) -> str:
    result = []
    for index, char in enumerate(text):
        result.append(char)
        if char.isalnum() and index + 1 < len(text) and text[index + 1].isalnum() and randomizer.random() < density:
            result.append(" ")
    return "".join(result)

def remove_random_spaces(text: str, randomizer: random.Random) -> str:
    positions = [i for i, char in enumerate(text) if char.isspace()]
    if not positions:
        return text
    position = randomizer.choice(positions)
    return text[:position] + text[position + 1:]

def apply_digit_swap(text: str, randomizer: random.Random) -> str:
    result = []
    for char in text:
        choices = DIGIT_CONFUSABLES.get(char)
        if choices and randomizer.random() < 0.35:
            result.append(randomizer.choice(choices))
        else:
            result.append(char)
    return "".join(result)

def flip_random_case(text: str, randomizer: random.Random) -> str:
    return "".join(char.swapcase() if char.isalpha() and randomizer.random() < 0.35 else char for char in text)

def apply_unicode_confusables(text: str, randomizer: random.Random) -> str:
    return "".join(UNICODE_CONFUSABLES.get(char.casefold(), char) if char.isalpha() and randomizer.random() < 0.10 else char for char in text)

def generate_variant(text: str, operations: list[str], randomizer: random.Random) -> str:
    for operation in operations:
        if operation == "char_substitution":
            text = apply_char_substitution(text, randomizer)
        elif operation == "space_insertion":
            text = add_random_spaces(text, randomizer)
        elif operation == "space_removal":
            text = remove_random_spaces(text, randomizer)
        elif operation == "digit_swap":
            text = apply_digit_swap(text, randomizer)
        elif operation == "mixed_case":
            text = flip_random_case(text, randomizer)
        elif operation == "unicode_confusables":
            text = apply_unicode_confusables(text, randomizer)
        else:
            raise ValueError(f"Unknown noise operation: {operation}")
    return text

def stable_variant_id(original_id: str, source_id: str, label: str, variant_text: str, index: int) -> str:
    payload = "\0".join([original_id, source_id, label, variant_text, str(index)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

# Load reviewed annotations
def load_annotations(path: Path) -> list[dict]:
    with open(path, 'r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

# Load training annotations (exclude holdout)
annotations = load_annotations(ANNOTATED_PATH)
test_rows = load_annotations(TEST_PATH)

test_sample_ids = {row["sample_id"] for row in test_rows}
test_texts = {normalize_for_leakage(row["text"]) for row in test_rows}

# Filter to training annotations (not in holdout)
training = [a for a in annotations if a["sample_id"] not in test_sample_ids]
print(f"Training annotations: {len(training)}")
print(f"Holdout texts: {len(test_texts)}")

# Generate variants
randomizer = random.Random(RANDOM_SEED)
quotient, remainder = divmod(MIN_VARIANTS, len(training))
variants = []

for parent_index, original in enumerate(training):
    count = quotient + (1 if parent_index < remainder else 0)
    count = min(count, MAX_VARIANTS_PER_ANNOTATION)

    seen_for_parent = {normalize_for_leakage(original["text"])}
    attempts = 0
    made = 0
    max_attempts = max(1000, count * 100)

    while made < count and attempts < max_attempts:
        attempts += 1
        operation_count = randomizer.randint(1, min(4, len(NOISE_OPERATIONS)))
        operations = randomizer.sample(NOISE_OPERATIONS, k=operation_count)
        variant_text = generate_variant(original["text"], operations, randomizer)
        normalized = normalize_for_leakage(variant_text)

        if not normalized or normalized in seen_for_parent:
            continue
        if normalized in test_texts:
            continue

        seen_for_parent.add(normalized)

        variants.append({
            "variant_id": stable_variant_id(
                original["sample_id"], original["source_id"], original["label"],
                variant_text, made,
            ),
            "original_id": original["sample_id"],
            "source_id": original["source_id"],
            "variant_text": variant_text,
            "original_text": original["text"],
            "label": original["label"],
            "fl_class_id": original["fl_class_id"],
            "entity_type": original["entity_type"],
            "is_precautionary": original["is_precautionary"],
            "variant_source": "augmented",
            "variation_operations": "|".join(operations),
            "review_status": "synthetic_variant_inherits_reviewed_parent_label",
            "parent_annotation_status": original["annotation_status"],
            "parent_annotator": original["annotator"],
            "normalized_original": normalize_for_leakage(original["text"]),
            "normalized_variant": normalized,
        })
        made += 1

    if made != count:
        print(f"Warning: Generated {made}/{count} unique variants for parent {original['sample_id']}")

# Write output
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
fieldnames = [
    "variant_id", "original_id", "source_id", "variant_text", "original_text",
    "label", "fl_class_id", "entity_type", "is_precautionary", "variant_source",
    "variation_operations", "review_status", "parent_annotation_status",
    "parent_annotator", "normalized_original", "normalized_variant",
]

with open(OUTPUT_PATH, 'w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(variants)

print(f"\nWrote {len(variants):,} variants to {OUTPUT_PATH}")
print(f"Unique variant IDs: {len(set(v['variant_id'] for v in variants)):,}")

# Leakage check
variant_texts = {v["normalized_variant"] for v in variants}
phrase_overlap = variant_texts & test_texts
if phrase_overlap:
    print(f"WARNING: {len(phrase_overlap)} variants overlap with holdout")
else:
    print("✓ No phrase leakage into holdout")