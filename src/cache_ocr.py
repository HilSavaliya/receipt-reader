"""Run OCR over every receipt image once and save the lines, so evaluation is quick.

Run:  python -m src.cache_ocr --data path/to/SROIE/data
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.ocr import image_to_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    args = ap.parse_args()
    out = args.data / "rapidocr"
    out.mkdir(exist_ok=True)
    images = sorted((args.data / "img").glob("*.jpg"))
    for n, img in enumerate(images, 1):
        target = out / (img.stem + ".json")
        if not target.exists():
            target.write_text(json.dumps([asdict(ln) for ln in image_to_lines(str(img))]))
        if n % 50 == 0:
            print(f"{n}/{len(images)}", flush=True)


if __name__ == "__main__":
    main()
