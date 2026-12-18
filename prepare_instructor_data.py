"""Prepare balanced external datasets for the instructor's demonstration."""
import argparse
import csv
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

LABELS = {
    "very_negative": 0, "negative": 1, "neutral": 2,
    "positive": 3, "very_positive": 4,
}
WB_URL = "https://huggingface.co/datasets/Hplss/wb-review-dataset"
KK_URL = "https://huggingface.co/datasets/Darmm/darmm-sentiment-kk"
FIELDS = ["id", "text", "label", "language", "source_url",
          "source_type", "source_id", "group_id"]


def normalized(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def clean(text):
    return " ".join(text.split())


def kazakh_rows(path):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["domain"] not in {"commerce", "products"}:
                continue
            rows.append({
                "id": f"kk-{row['id']}", "text": clean(row["text"]),
                "label": LABELS[row["label"]], "language": "kk",
                "source_url": KK_URL, "source_type": row["source"],
                "source_id": row["id"], "group_id": f"kk-{row['id']}",
            })
    return rows


def russian_rows(path):
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            text = clean(row["text"])
            if not 25 <= len(text) <= 220:
                continue
            if re.search(r"[@\d]|https?://|www\.|\b(?:адрес|номер заказа|заказ №)\b", text, re.I):
                continue
            if not re.search(r"[а-яё]", text, re.I) or re.search(r"[әғқңөүұіһ]", text, re.I):
                continue
            rows.append({
                "id": f"wb-{row['review_id']}", "text": text,
                "label": int(row["rating"]) - 1, "language": "ru",
                "source_url": WB_URL, "source_type": "real_review",
                "source_id": row["review_id"], "group_id": f"wb-{row['product_id']}",
            })
    return rows


def balanced(rows, count, seen_texts, seen_groups, rng):
    selected = []
    for label in range(5):
        candidates = [row for row in rows if row["label"] == label]
        rng.shuffle(candidates)
        class_rows = []
        for row in candidates:
            key = normalized(row["text"])
            if not key or key in seen_texts or row["group_id"] in seen_groups:
                continue
            seen_texts.add(key)
            seen_groups.add(row["group_id"])
            class_rows.append(row)
            if len(class_rows) == count:
                break
        if len(class_rows) != count:
            raise ValueError(f"Not enough examples for label {label}: {len(class_rows)}")
        selected.extend(class_rows)
    return selected


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True,
                        help="Directory containing wb.csv, kk_train.jsonl and kk_val.jsonl")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(1409)
    args.output.mkdir(parents=True, exist_ok=True)
    with args.reference.open(encoding="utf-8", newline="") as stream:
        seen_texts = {normalized(row["text"]) for row in csv.DictReader(stream)}
    seen_groups = set()
    ru = russian_rows(args.raw / "wb.csv")
    # Reserve validation examples before choosing training examples.
    val = balanced(kazakh_rows(args.raw / "kk_val.jsonl"), 8,
                   seen_texts, seen_groups, rng)
    val += balanced(ru, 8, seen_texts, seen_groups, rng)
    train = balanced(kazakh_rows(args.raw / "kk_train.jsonl"), 60,
                     seen_texts, seen_groups, rng)
    train += balanced(ru, 60, seen_texts, seen_groups, rng)
    rng.shuffle(train)
    rng.shuffle(val)
    for split, rows in (("train", train), ("validation", val)):
        path = args.output / f"instructor_{split}.csv"
        write_csv(path, rows)
        print(path, len(rows), dict(Counter((r["language"], r["label"]) for r in rows)))
        print("Source types:", dict(Counter(r["source_type"] for r in rows)))


if __name__ == "__main__":
    main()
