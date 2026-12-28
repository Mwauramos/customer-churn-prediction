# Customer Churn Prediction & Customer Value Exposure

[Open the interactive demo](https://mwauramos-customer-churn.streamlit.app)

I developed this end-to-end churn analysis using the Iranian Churn dataset from the [UCI Machine Learning Repository](https://doi.org/10.24432/C5JW3Z). The project investigates whether customer attributes can estimate churn risk and how those estimates could support carefully qualified retention planning.

> Predictive associations do not establish causes. UCI calls `Customer Value` a calculated value measure; it is not documented as audited revenue or a currency amount. The scenario analysis therefore reports value-proxy exposure, not revenue saved or ROI.

## Project status

This repository contains a reproducible analysis pipeline, model comparison, evaluation report, explainability outputs, automated checks, and an interactive Streamlit demo. The analysis is exploratory: the anonymized, single-period dataset has no customer identifier or dated snapshots, so it cannot establish future-period performance or produce an operational outreach list.

## Held-out model results

The primary histogram gradient-boosting model excludes `Status` and `Customer Value`, whose field definitions are brief. On a grouped test partition of 628 records it achieved **0.948 PR-AUC**, **0.988 ROC-AUC**, **0.878 recall**, and **0.827 precision** at the validation-selected F1 threshold of 0.397. The all-predictor candidate is reported as a sensitivity comparison, not used to choose the primary feature policy.

| Test metric | Result |
|---|---:|
| PR-AUC | 0.948 |
| ROC-AUC | 0.988 |
| Recall | 0.878 |
| Precision | 0.827 |
| Brier score | 0.031 |

### Feature-set sensitivity

Each row is the strongest candidate by validation PR-AUC within that feature set. Thresholds are selected on validation data; test results are shown for comparison and do not select the primary feature policy.

| Candidate | Validation PR-AUC | Held-out PR-AUC | Held-out ROC-AUC | Threshold |
|---|---:|---:|---:|---:|
| Primary: excluding `Status` and `Customer Value` | 0.936 | 0.948 | 0.988 | 0.397 |
| All documented predictors | 0.949 | 0.953 | 0.987 | 0.429 |

### Model evaluation

![Precision-recall curve for the held-out test partition](reports/figures/precision_recall_curve.png)

![Calibration curve for the held-out test partition](reports/figures/calibration_curve.png)

### Churn patterns and model explanation

![Churn prevalence in the UCI dataset](reports/figures/churn_prevalence.png)

![SHAP summary plot for the selected model](reports/figures/shap_summary.png)

Read the [full analysis report](reports/analysis_report.md) for data-quality findings, model comparison, age-group results, and interpretation limits.

## Results and artifacts

Run the analysis once to create `models/` and generated `reports/` outputs. The report includes data checks, EDA, grouped train/validation/test evaluation, threshold selection, calibration, age-group performance, limitations, and reproducibility notes.

- [Analysis report](reports/analysis_report.md)
- [Data source and attribution](DATA_SOURCE.md)
- [Data dictionary](documentation/data_dictionary.md)
- [Model card](reports/model_card.md)
- Figures and result tables: `reports/figures/` and `reports/tables/`

The fitted model bundle and metadata are included so the Streamlit demo can start without retraining. The app's `requirements.txt` contains only its runtime dependencies; `requirements-lock.txt` pins the full analysis and notebook environment. The analysis script can rebuild the model and generated report outputs locally. The raw source CSV and archive are included unchanged for reproducibility under the dataset's CC BY 4.0 license.

## Data and methodology

UCI reports 3,150 records, no missing values, predictors aggregated over months 1–9, a months 10–12 planning gap, and a churn label at month 12. The pipeline checks the structural claims against the downloaded file. All exact duplicate rows are retained because the dataset has no customer identifier to distinguish repeated records from different customers with identical attributes. Identical predictor profiles are grouped so they do not cross data partitions.

The pipeline compares a prior-only dummy baseline, logistic regression, random forest, histogram gradient boosting, and XGBoost. It uses group-stratified cross-validation on training data; Random Forest tuning performance is reported with nested four-fold outer and three-fold inner CV. Validation PR-AUC selects each feature-set candidate, and validation F1 selects its demonstration threshold. The held-out test set reports both candidates without selecting the primary feature policy. The primary model excludes `Status` and `Customer Value`; the all-predictor candidate remains a sensitivity comparison because these fields have limited definitions.

See [reports/analysis_report.md](reports/analysis_report.md) for the run-specific findings and methodological limits.

## Setup on Windows PowerShell

Python 3.14.7 was used for the local environment. From the project root:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

Activating the environment is optional. Calling its Python directly avoids PowerShell execution-policy issues.

## Run the complete analysis and application

```powershell
.\.venv\Scripts\python.exe scripts\run_analysis.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The analysis command validates the source data, creates EDA tables and figures, trains and compares models, writes held-out risk and evaluation outputs, calculates SHAP values, and saves the final model under `models/`. The Streamlit command starts the local interactive demo. Held-out sample rows are anonymous examples, not an operational customer-contact list.

### Optional public hosting

**Live demo:** [Customer Churn Prediction & Risk Analytics](https://mwauramos-customer-churn.streamlit.app)

The app is hosted on Streamlit Community Cloud from this repository's `main` branch and `app.py`, using Python 3.14. The committed model bundle allows the app to start without retraining. The app uses the public UCI dataset and requires no secrets. Community Cloud hosting is free according to [Streamlit's deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud).

To run automated checks:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

All three notebooks are completed and executed: `notebooks/01_data_understanding.ipynb` documents data quality, `notebooks/02_exploratory_analysis.ipynb` covers exploratory analysis, and `notebooks/03_model_evaluation.ipynb` summarizes model evaluation. In VS Code, select `.venv\Scripts\python.exe` as the notebook kernel to reproduce them.

## Repository layout

```text
data/raw/                Preserved UCI ZIP and original CSV
notebooks/               Data understanding, EDA, and model evaluation
src/customer_churn/      Data checks, EDA, modeling, reporting
scripts/run_analysis.py  Rebuilds analysis outputs from the raw CSV
reports/                 Generated report, figures, and result tables
models/                  Model bundle and metadata used by the Streamlit demo
app.py                   Local Streamlit demonstration
tests/                   Automated data and split integrity checks
```

## Responsible use and limitations

- One anonymized dataset from one provider and one period; transport to other telecom markets is unknown.
- UCI documents the feature window, but the underlying collection and variable-construction process cannot be independently audited here.
- No customer ID means duplicate rows cannot be adjudicated and individuals cannot be contacted.
- `Status` and `Customer Value` have limited definitions; the report compares a model excluding both as a sensitivity check.
- Customer Value is not verified revenue, profit, or currency. No campaign costs, response data, or causal intervention effects are supplied.
- Age-group comparisons are descriptive and are not a complete fairness audit.
- Model explanations describe associations used by the fitted model; they do not identify causes.
- The validation-selected threshold is a technical comparison point. A real deployment threshold requires business costs, capacity, consent, and prospective testing.

## License

The project code is licensed under the [MIT License](LICENSE). The UCI dataset is separately licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and retains its attribution in [DATA_SOURCE.md](DATA_SOURCE.md).
