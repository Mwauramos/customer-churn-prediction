# Model card

## Model purpose

Demonstrate a reproducible churn-risk modeling workflow on the UCI Iranian Churn dataset. This is a portfolio and analysis artifact, not a production customer decision system.

## Intended use

Exploratory analysis, model comparison, teaching, and a local demonstration of probability scoring on anonymous examples from the same dataset.

## Out-of-scope use

Automatic account action, customer contact, pricing, eligibility decisions, claims of revenue saved, or deployment to another provider without prospective external validation and appropriate governance.

## Data and target

The source contains 3,150 anonymized rows, 13 predictors, and a binary churn target. UCI describes predictor aggregation over months 1–9 and churn status at month 12. There are no customer IDs or dated snapshots. The exact duplicate count, source hash, feature definitions, and split sizes are generated in `reports/analysis_report.md` and `reports/tables/`.

## Training and selection

The run script creates approximate 60/20/20 grouped stratified train, validation, and test partitions. Identical predictor profiles are kept in one partition. Preprocessing is fit within scikit-learn pipelines. Fixed-hyperparameter models use four-fold grouped cross-validation; Random Forest tuning performance uses nested four-fold outer and three-fold inner CV. The primary candidate excludes `Status` and `Customer Value` because their definitions are brief. Validation PR-AUC selects the strongest model within each feature set, and validation F1 chooses its demonstration threshold. Test results for the primary and all-predictor sensitivity candidates are reported without using the test set to select the primary feature policy.

## Performance

The current primary run selected histogram gradient boosting without `Status` or `Customer Value`. On the grouped held-out test partition, it achieved PR-AUC 0.948, ROC-AUC 0.988, recall 0.878, precision 0.827, and Brier score 0.031 at the validation-selected F1 threshold of 0.397. The all-predictor sensitivity candidate achieved test PR-AUC 0.953 and ROC-AUC 0.987. The full feature-set comparison and plots are in `analysis_report.md` and `figures/`. Performance on this dataset is not evidence of performance in future periods or other populations.

## Explainability

Permutation importance on validation data and a SHAP permutation summary describe the fitted model's behavior using raw feature inputs passed through the complete pipeline. The run checks SHAP local additivity against model probabilities and records the maximum residual in the analysis report. Neither method identifies causal churn drivers. Correlated inputs can distribute importance. If SHAP generation fails in a new environment, the run records the failure and omits stale SHAP outputs; permutation importance remains available.

## Fairness and limitations

Age-group precision and recall are reported descriptively on held-out data. For groups with no churn or no predicted churn cases, the corresponding metric is marked not estimable; zero-event and small groups do not support fairness conclusions. The available fields do not support a full fairness audit. Exact duplicates cannot be resolved without identifiers. Customer Value is not verified revenue or a documented currency amount.

## Human oversight

Any real-world use would require verified data timing, identity and privacy safeguards, subgroup assessment, calibrated probabilities on prospective data, a business-approved threshold, and a controlled retention experiment. The current project has none of these deployment prerequisites.
