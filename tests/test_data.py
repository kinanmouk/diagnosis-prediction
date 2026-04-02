from diagnosis_prediction.data import generate_synthetic_data

def test_generate_synthetic_data_has_expected_columns():
    df = generate_synthetic_data(n_rows=50, seed=1)
    expected = {
        "patient_id", "age", "bmi", "systolic_bp", "diastolic_bp", "heart_rate",
        "lab_glucose", "lab_crp", "symptom_score", "sex", "smoking_status",
        "family_history", "medication_adherence", "diagnosis_present"
    }
    assert expected.issubset(df.columns)

def test_generate_synthetic_data_row_count():
    df = generate_synthetic_data(n_rows=77, seed=1)
    assert len(df) == 77
