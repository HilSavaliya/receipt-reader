"""Read a folder of receipt photos and write one row per receipt to a CSV file.

Run:  python read_receipts.py photos/ receipts.csv
"""
import csv
import sys
from pathlib import Path

from src.csv_safety import safe_csv_text
from src.date import find_date
from src.ocr import image_to_lines
from src.total import predict_total
from src.predict import load_model


def main(folder: str, out: str):
    model = load_model()
    photos = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "date", "total"])
        for p in photos:
            lines = image_to_lines(str(p))
            d = find_date(lines)
            t = predict_total(model, lines)
            w.writerow([safe_csv_text(p.name), d.isoformat() if d else "", f"{t:.2f}" if t is not None else ""])
            print(p.name, d, t)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python read_receipts.py <photo folder> <output.csv>")
    main(sys.argv[1], sys.argv[2])
