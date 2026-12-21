from pathlib import Path

import joblib

MODEL = Path(__file__).resolve().parent.parent / "models" / "total_model.joblib"


def load_model(path: Path = MODEL):
    if not path.exists():
        raise FileNotFoundError("No trained model yet. Run: python -m src.train --data <SROIE data folder>")
    return joblib.load(path)
