import json
from pathlib import Path

from diagnosis_prediction.config import ARTIFACTS_DIR

def evaluate() -> dict:
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError("Metrics file not found. Run training first.")
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)

if __name__ == "__main__":
    print(evaluate())
