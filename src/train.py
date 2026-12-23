"""Train a receipt total selector and report receipt-held-out evaluation.

Example: python -m src.train --data sroie/data
Expected dataset folders: box/*.csv (or .txt), key/*.json, optionally rapidocr/*.json.
The training data is never copied into the generated model or project.
"""
import argparse
from dataclasses import dataclass
import json
import math
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold

from src.predict import MODEL
from src.receipt import Line, read_lines
from src.total import candidates, keyword_rule, largest_amount, predict_total


@dataclass
class Receipt:
    name: str
    total: float
    lines: list[Line]
    ocr: list[Line] | None = None


def cents(value):
    return round(value * 100)


def load_receipts(data: Path, skipped: list[str] | None = None) -> list[Receipt]:
    receipts = []
    for key in sorted((data / "key").glob("*.json")):
        label = json.loads(key.read_text(encoding="utf-8"))
        total = label.get("total")
        if total is None or (isinstance(total, str) and not total.strip()):
            if skipped is not None:
                skipped.append(key.stem)
            continue
        if isinstance(total, (float, int)) and not isinstance(total, bool):
            target = float(total)
        elif isinstance(total, str):
            normalized = re.sub(r"^(?:RM|\$)\s*", "", total.strip(), flags=re.I).replace(",", "")
            if not re.fullmatch(r"[+-]?\d+(?:\.\d{1,2})?", normalized):
                raise ValueError(f"Ambiguous or invalid total label: {key.name}")
            target = float(normalized)
        else:
            raise ValueError(f"Missing or invalid total label: {key.name}")
        if not math.isfinite(target):
            raise ValueError(f"Invalid total label: {key.name}")
        box = next((data / "box" / (key.stem + ext) for ext in (".csv", ".txt")
                    if (data / "box" / (key.stem + ext)).is_file()), None)
        if box is None:
            raise FileNotFoundError(f"Missing OCR boxes for: {key.name}")
        lines = read_lines(box)
        cache = data / "rapidocr" / (key.stem + ".json")
        ocr = None
        if cache.is_file():
            ocr = [Line(**row) for row in json.loads(cache.read_text(encoding="utf-8"))]
        receipts.append(Receipt(key.stem, target, lines, ocr))
    if not receipts:
        raise ValueError("No labelled receipts found. Expected key/*.json and box/*.csv or .txt.")
    return receipts


def fit(receipts: list[Receipt]):
    features, targets = [], []
    for receipt in receipts:
        values, X = candidates(receipt.lines)
        if len(values):
            features.append(X)
            targets.extend(int(cents(v) == cents(receipt.total)) for v in values)
    if not features or set(targets) != {0, 1}:
        raise ValueError("Training needs both correct and incorrect amount candidates.")
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, max_leaf_nodes=15,
        min_samples_leaf=10, random_state=42,
    ).fit(np.concatenate(features), targets)


def evaluate(receipts: list[Receipt], folds: int = 5):
    if not 2 <= folds <= len(receipts):
        raise ValueError("Choose between 2 folds and one fold per labelled receipt.")
    scores = {domain: dict(total=0, largest=0, keyword=0, model=0)
              for domain in ("clean_text", "ocr_cache")}
    split = KFold(n_splits=folds, shuffle=True, random_state=42)
    for train_ids, test_ids in split.split(receipts):
        model = fit([receipts[i] for i in train_ids])
        for i in test_ids:
            r = receipts[i]
            for domain, lines in (("clean_text", r.lines), ("ocr_cache", r.ocr)):
                if lines is None:
                    continue
                row = scores[domain]
                row["total"] += 1
                for name, value in (
                    ("largest", largest_amount(lines)),
                    ("keyword", keyword_rule(lines)),
                    ("model", predict_total(model, lines)),
                ):
                    row[name] += int(value is not None and cents(value) == cents(r.total))
    return {
        domain: {"receipts": row["total"], **{
            f"{name}_accuracy_pct": round(100 * row[name] / row["total"], 1)
            for name in ("largest", "keyword", "model")}}
        for domain, row in scores.items() if row["total"]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output", type=Path, default=MODEL)
    args = parser.parse_args()
    skipped = []
    receipts = load_receipts(args.data, skipped)
    report = {"skipped_missing_totals": len(skipped), **evaluate(receipts, args.folds)}
    print(json.dumps(report, indent=2))
    model = fit(receipts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output)
    print(f"Saved trained model: {args.output}")


if __name__ == "__main__":
    main()
