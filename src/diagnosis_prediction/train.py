from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from diagnosis_prediction.config import load_config, DATA_RAW_DIR, ARTIFACTS_DIR
from diagnosis_prediction.features import build_preprocessor, validate_columns
from diagnosis_prediction.utils import ensure_dir, save_json

def train() -> dict:
    config = load_config()
    data_path = DATA_RAW_DIR / "synthetic_clinical_data.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Data not found at {data_path}. Run python -m diagnosis_prediction.data first.")

    df = pd.read_csv(data_path)
    target = config["target_column"]
    numeric = config["features"]["numeric"]
    categorical = config["features"]["categorical"]
    validate_columns(df, [target] + numeric + categorical)

    X = df[numeric + categorical]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config["test_size"], random_state=config["random_state"], stratify=y
    )

    preprocessor = build_preprocessor(numeric, categorical)
    models = {}

    if config["models"]["logistic_regression"]["enabled"]:
        models["logistic_regression"] = LogisticRegression(
            max_iter=config["models"]["logistic_regression"]["max_iter"],
            random_state=config["random_state"],
        )

    if config["models"]["random_forest"]["enabled"]:
        models["random_forest"] = RandomForestClassifier(
            n_estimators=config["models"]["random_forest"]["n_estimators"],
            max_depth=config["models"]["random_forest"]["max_depth"],
            random_state=config["random_state"],
        )

    results = {}
    fitted_pipelines = {}

    for name, model in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ])
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        results[name] = {
            "auc": float(roc_auc_score(y_test, probabilities)),
            "precision": float(precision_score(y_test, predictions)),
            "recall": float(recall_score(y_test, predictions)),
            "f1": float(f1_score(y_test, predictions)),
        }
        fitted_pipelines[name] = pipeline

    best_model_name = max(results, key=lambda k: results[k]["auc"])
    best_pipeline = fitted_pipelines[best_model_name]

    ensure_dir(ARTIFACTS_DIR)
    joblib.dump(best_pipeline, ARTIFACTS_DIR / "model.joblib")
    save_json({"best_model": best_model_name, "metrics": results}, ARTIFACTS_DIR / "metrics.json")

    return {"best_model": best_model_name, "metrics": results}

if __name__ == "__main__":
    training_results = train()
    print(training_results)
