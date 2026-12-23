"""Test CSV output with fictional malicious filenames, no OCR or model dependency."""
import csv
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import read_receipts
from src.csv_safety import safe_csv_text


class CsvSafetyTests(unittest.TestCase):
    def test_formula_like_text(self):
        for value in ("=1+1", "+3", "-3", "@SUM(A1)", " =1", "\ttext", "\ufeff=1"):
            self.assertTrue(safe_csv_text(value).startswith("'"))
        self.assertEqual(safe_csv_text("receipt-0001.png"), "receipt-0001.png")

    def test_export_neutralizes_formula_filename(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "=1+1.png").touch()
            out = root / "output.csv"
            with patch.object(read_receipts, "load_model"), patch.object(read_receipts, "image_to_lines"), patch.object(read_receipts, "find_date", return_value=date(2024, 1, 1)), patch.object(read_receipts, "predict_total", return_value=27.0):
                read_receipts.main(str(root), str(out))
            with out.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(rows, [{"file": "'=1+1.png", "date": "2024-01-01", "total": "27.00"}])


if __name__ == "__main__":
    unittest.main()
