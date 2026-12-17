# Customer Churn Prediction & Revenue Risk Analytics

An exploratory, reproducible machine-learning project using the Iranian Churn dataset from the UCI Machine Learning Repository. The goal is to assess whether customer information aggregated over months 1–9 can help predict churn recorded at month 12, then translate calibrated risk estimates into carefully qualified retention scenarios.

Predictive associations will not be described as causes. `Customer Value` will not be treated as verified revenue without evidence about how UCI defines it. The project will be built phase by phase, with data timing and potential leakage assessed before modeling.

## Status

Phase 1 — local project foundation and source-data acquisition.

## Project structure

- `data/raw/` — unchanged UCI download and extracted source CSV
- `data/processed/` — derived data, created only after validation
- `notebooks/` — exploration and analysis notebooks
- `src/` — reusable project code, introduced as needed
- `reports/` — project findings and model documentation

## Dataset

UCI Iranian Churn, dataset ID 563. UCI reports 3,150 customer records. Predictors other than churn summarize the first nine months; churn status is measured at the end of month 12, with months 10–12 designated as a planning gap. See [DATA_SOURCE.md](DATA_SOURCE.md) for attribution, license, download details, and checksum.

## Initial setup

Python 3.14 is the local project interpreter. From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab
```

Use your installed Python 3.14 interpreter when creating the environment. Do not use the Python 3.15 launcher default for this project yet.

## Current scope

The current deliverable is the reproducible project foundation and original dataset copy. No churn model, causal claim, or verified revenue estimate has been produced yet.
