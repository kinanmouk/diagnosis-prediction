import joblib
import pandas as pd

from diagnosis_prediction.config import DATA_RAW_DIR, ARTIFACTS_DIR
from diagnosis_prediction.utils import ensure_dir

def predict() -> pd.DataFrame:
    model_path = ARTIFACTS_DIR / "model.joblib"
    data_path = DATA_RAW_DIR / "synthetic_clinical_data.csv"
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Run training first.")
    if not data_path.exists():
        raise FileNotFoundError("Input data not found. Generate data first.")

    model = joblib.load(model_path)
    df = pd.read_csv(data_path)
    X = df.drop(columns=["diagnosis_present"], errors="ignore")
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)

    output = df.copy()
    output["predicted_probability"] = probs.round(4)
    output["predicted_label"] = preds

    ensure_dir(ARTIFACTS_DIR)
    output_path = ARTIFACTS_DIR / "predictions.csv"
    output.to_csv(output_path, index=False)
    return output.head(10)

if __name__ == "__main__":
    print(predict())
