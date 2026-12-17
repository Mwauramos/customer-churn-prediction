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

The run script creates approximate 60/20/20 grouped stratified train, validation, and test partitions. Identical predictor profiles are kept in one partition. Preprocessing is fit within scikit-learn pipelines. Four-fold grouped cross-validation runs on training data; a compact Random Forest search uses average precision. Validation PR-AUC selects the model, and validation F1 chooses a demonstration threshold. The test partition remains out of model selection and is evaluated once.

## Performance

Run `scripts/run_analysis.py` to populate the model comparison, thresholded test metrics, ROC/precision-recall curves, calibration plot, and confusion matrix. The report records the resulting values. Performance on this dataset is not evidence of performance in future periods or other populations.

## Explainability

Permutation importance on validation data and optional SHAP plots describe the fitted model's behavior. Neither method identifies causal churn drivers. Correlated inputs can distribute importance.

## Fairness and limitations

Age-group precision and recall are reported descriptively on held-out data. Sample sizes vary; the available fields do not support a full fairness audit. Exact duplicates cannot be resolved without identifiers. `Status` and `Customer Value` have limited definitions; an alternate feature set excludes both. Customer Value is not verified revenue or a documented currency amount.

## Human oversight

Any real-world use would require verified data timing, identity and privacy safeguards, subgroup assessment, calibrated probabilities on prospective data, a business-approved threshold, and a controlled retention experiment. The current project has none of these deployment prerequisites.
