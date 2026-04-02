from pathlib import Path
import numpy as np
import pandas as pd

from diagnosis_prediction.config import DATA_RAW_DIR
from diagnosis_prediction.utils import ensure_dir

def generate_synthetic_data(n_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 90, n_rows)
    bmi = rng.normal(28, 6, n_rows).clip(16, 55)
    systolic_bp = rng.normal(128, 18, n_rows).clip(85, 220)
    diastolic_bp = rng.normal(79, 12, n_rows).clip(45, 140)
    heart_rate = rng.normal(78, 14, n_rows).clip(40, 160)
    lab_glucose = rng.normal(110, 30, n_rows).clip(55, 350)
    lab_crp = rng.gamma(shape=2.2, scale=2.5, size=n_rows).clip(0, 80)
    symptom_score = rng.integers(0, 11, n_rows)

    sex = rng.choice(["F", "M"], size=n_rows)
    smoking_status = rng.choice(["never", "former", "current"], size=n_rows, p=[0.52, 0.28, 0.20])
    family_history = rng.choice(["no", "yes"], size=n_rows, p=[0.62, 0.38])
    medication_adherence = rng.choice(["low", "medium", "high"], size=n_rows, p=[0.22, 0.43, 0.35])

    linear_score = (
        0.03 * (age - 50)
        + 0.04 * (bmi - 27)
        + 0.02 * (systolic_bp - 120)
        + 0.03 * (lab_glucose - 100)
        + 0.10 * symptom_score
        + 0.16 * (smoking_status == "current")
        + 0.18 * (family_history == "yes")
        - 0.12 * (medication_adherence == "high")
        + rng.normal(0, 1.0, n_rows)
    )
    probability = 1 / (1 + np.exp(-(linear_score - 2.8)))
    diagnosis_present = rng.binomial(1, probability)

    df = pd.DataFrame({
        "patient_id": [f"P{100000+i}" for i in range(n_rows)],
        "age": age,
        "bmi": bmi.round(1),
        "systolic_bp": systolic_bp.round(0),
        "diastolic_bp": diastolic_bp.round(0),
        "heart_rate": heart_rate.round(0),
        "lab_glucose": lab_glucose.round(1),
        "lab_crp": lab_crp.round(2),
        "symptom_score": symptom_score,
        "sex": sex,
        "smoking_status": smoking_status,
        "family_history": family_history,
        "medication_adherence": medication_adherence,
        "diagnosis_present": diagnosis_present,
    })

    # Add a little missingness for realism
    for col in ["bmi", "lab_glucose", "smoking_status", "medication_adherence"]:
        mask = rng.random(n_rows) < 0.04
        df.loc[mask, col] = np.nan

    return df

def write_synthetic_data(path: Path | None = None) -> Path:
    ensure_dir(DATA_RAW_DIR)
    if path is None:
        path = DATA_RAW_DIR / "synthetic_clinical_data.csv"
    df = generate_synthetic_data()
    df.to_csv(path, index=False)
    return path

if __name__ == "__main__":
    output_path = write_synthetic_data()
    print(f"Wrote synthetic data to {output_path}")
