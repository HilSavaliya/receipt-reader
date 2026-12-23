"""Synthetic fixture tests; never require the real dataset or any real receipt."""
import json

import joblib
import pytest

from src.predict import load_model
from src.total import predict_total
from src.train import evaluate, fit, load_receipts


def write_fixture(folder, n=20):
    (folder / "key").mkdir()
    (folder / "box").mkdir()
    for i in range(n):
        total = 15 + i
        (folder / "key" / f"{i:03}.json").write_text(json.dumps({"total": f"{total:.2f}"}))
        rows = [f"ITEMS {total - 1:.2f}", "TAX 1.00", f"TOTAL {total:.2f}",
                f"CASH {total + 20:.2f}", "CHANGE 20.00"]
        (folder / "box" / f"{i:03}.csv").write_text("\n".join(
            f"0,{y*15},200,{y*15},200,{y*15+10},0,{y*15+10},{text}"
            for y, text in enumerate(rows)))


def test_train_evaluate_serialize(tmp_path):
    write_fixture(tmp_path)
    receipts = load_receipts(tmp_path)
    report = evaluate(receipts, 5)
    assert report["clean_text"]["receipts"] == 20
    assert 0 <= report["clean_text"]["model_accuracy_pct"] <= 100
    assert report["clean_text"]["keyword_accuracy_pct"] == 100
    path = tmp_path / "model.joblib"
    joblib.dump(fit(receipts), path)
    assert predict_total(load_model(path), receipts[0].lines) == receipts[0].total


def test_missing_or_invalid_data_fails(tmp_path):
    with pytest.raises(ValueError, match="No labelled receipts"):
        load_receipts(tmp_path)
