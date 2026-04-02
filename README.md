# Diagnosis Prediction Repository

A clean, research-oriented starter repository for **diagnosis prediction** using tabular clinical-style data.

**Important:** This project is for **research, prototyping, and portfolio demonstration only**. It is **not for clinical use**, diagnosis, treatment, or medical decision-making.

## What this repo includes

- A reproducible Python project layout
- Synthetic sample data generator
- Data validation and preprocessing pipeline
- Baseline training script using logistic regression and random forest
- Evaluation script with AUC, precision, recall, F1, and calibration
- Inference script for batch prediction
- Unit tests
- GitHub Actions CI workflow

## Repository structure

```text
diagnosis-prediction-repo/
├── .github/workflows/ci.yml
├── configs/config.yaml
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── 01_eda_template.ipynb
├── src/diagnosis_prediction/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
├── tests/
│   ├── test_data.py
│   └── test_features.py
├── .gitignore
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## Quickstart

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate synthetic data

```bash
python -m diagnosis_prediction.data
```

This writes:
- `data/raw/synthetic_clinical_data.csv`

### 4. Train baseline models

```bash
python -m diagnosis_prediction.train
```

This writes:
- `artifacts/model.joblib`
- `artifacts/metrics.json`

### 5. Run evaluation

```bash
python -m diagnosis_prediction.evaluate
```

### 6. Run batch inference

```bash
python -m diagnosis_prediction.predict
```

## Target variable

The default synthetic target is `diagnosis_present`, a binary label that simulates whether a diagnosis is present.

In a real project, this label should come from:
- chart review
- validated clinician adjudication
- verified coding workflows
- carefully defined inclusion / exclusion criteria

## Suggested next improvements

- Add experiment tracking
- Add model cards and datasheets
- Add calibration reporting by subgroup
- Add temporal validation
- Add feature drift monitoring
- Add fairness analysis and clinical review

## Interview framing

If you use this repo in interviews, describe it as:
> a research/demo repository showing how I structure a clinical prediction pipeline with reproducibility, validation, and auditability in mind.

## Disclaimer

This repository is **not intended for use in patient care**.
