# Customer churn analysis report

## Executive summary

The UCI Iranian Churn file contains **3,150 customer records** and **14 fields**. Recorded churn prevalence is **15.7%** (495 churn labels). The published outcome framing describes predictors aggregated over months 1–9, a months 10–12 planning gap, and a churn label at month 12. It is a single customer-level dataset, so it does not support a true multi-period backtest.

The analysis selected **Gradient boosting** using validation PR-AUC from the **all documented predictors** feature set. On the untouched grouped test partition, PR-AUC was **0.953**, ROC-AUC **0.987**, recall **0.857**, precision **0.913**, and Brier score **0.027**, at a threshold of **0.42** selected on validation to maximize F1. This threshold is a comparison device, not a business optimum; campaign costs and intervention effects are unavailable.

These are associations and predictive estimates, not causal effects. `Customer Value` is a calculated value measure with no audited currency or revenue definition in the dataset documentation; value scenarios must be treated as illustrative exposure proxies.

## Data quality and scope

- Missing cells: **0**.
- Exact duplicate rows beyond the first: **300**. The source has no customer identifier; identical rows could be distinct customers or duplicate records. All rows are retained, and identical predictor profiles stay together across splits to reduce train/test leakage.
- Unique predictor profiles: **2,836**; profiles with conflicting churn labels: **14**.
- `Charge Amount` values observed: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]. UCI describes it as an ordinal charge level with 0 as the lowest and 9 as the highest. Any 10 values are recorded as source anomalies and retained; there is no basis for silently recoding them.
- The downloaded CSV headers contain inconsistent spacing; normalization is applied in memory only. The original CSV remains unchanged.
- SHA-256 of the local raw CSV: `90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1`.

## Exploratory findings

This is an exploratory analysis; tests were not pre-registered. The table below reports unadjusted association tests with Holm-adjusted p-values across the tested features. Statistical significance is not evidence of causation; the dataset is observational and some group sizes are small. Numeric comparisons use Mann–Whitney tests and rank-biserial effects; discrete-coded fields use chi-square tests and Cramer's V.

| feature                 | test                   |   effect | effect_label                |   p_adjusted_holm | details                                                                                                       |
|:------------------------|:-----------------------|---------:|:----------------------------|------------------:|:--------------------------------------------------------------------------------------------------------------|
| complains               | chi-square association |   0.53   | Cramer's V (2-column table) |         1.27e-193 | 0: 0.101; 1: 0.830                                                                                            |
| status                  | chi-square association |   0.498  | Cramer's V (2-column table) |         8.3e-171  | 1: 0.053; 2: 0.473                                                                                            |
| seconds_of_use          | Mann-Whitney U         |  -0.582  | rank-biserial correlation   |         4.17e-93  | medians                                                                                                       |
| customer_value          | Mann-Whitney U         |  -0.573  | rank-biserial correlation   |         2.99e-90  | medians                                                                                                       |
| frequency_of_use        | Mann-Whitney U         |  -0.545  | rank-biserial correlation   |         7.8e-82   | medians                                                                                                       |
| distinct_called_numbers | Mann-Whitney U         |  -0.479  | rank-biserial correlation   |         1.93e-63  | medians                                                                                                       |
| charge_amount           | chi-square association |   0.255  | Cramer's V (2-column table) |         1.43e-37  | 0: 0.238; 1: 0.070; 2: 0.058; 3: 0.035; 4: 0.013; 5: 0.000; 6: 0.000; 7: 0.000; 8: 0.000; 9: 0.000; 10: 0.000 |
| frequency_of_sms        | Mann-Whitney U         |  -0.354  | rank-biserial correlation   |         2.17e-35  | medians                                                                                                       |
| age_group               | chi-square association |   0.137  | Cramer's V (2-column table) |         2.4e-11   | 1: 0.000; 2: 0.177; 3: 0.161; 4: 0.200; 5: 0.012                                                              |
| tariff_plan             | chi-square association |   0.104  | Cramer's V (2-column table) |         1.97e-08  | 1: 0.168; 2: 0.024                                                                                            |
| subscription_length     | Mann-Whitney U         |  -0.0547 | rank-biserial correlation   |         0.158     | medians                                                                                                       |
| call_failure            | Mann-Whitney U         |  -0.0504 | rank-biserial correlation   |         0.158     | medians                                                                                                       |

Multiple-comparison-adjusted EDA output is in `tables/churn_associations.csv`. Figures are in `figures/`.

![Churn prevalence](figures/churn_prevalence.png)

![Feature distributions by recorded churn outcome](figures/feature_distributions_by_churn.png)

![Spearman associations among numeric fields](figures/spearman_correlations.png)

![Recorded churn rate by age group](figures/churn_by_age_group.png)

## Modeling and evaluation

Splits were approximately 60/20/20 and stratified by target while grouped by identical predictor profiles. All preprocessing is part of the training pipeline. Four-fold stratified group cross-validation is run on the training split. The Random Forest is tuned with a compact average-precision search on those training folds. Validation PR-AUC selects the model and validation F1 selects the operating threshold. The test set is used once for final reporting.

### Model comparison

| feature_set                         | model               |   cv_pr_auc_mean |   validation_pr_auc |   validation_roc_auc |
|:------------------------------------|:--------------------|-----------------:|--------------------:|---------------------:|
| all documented predictors           | Gradient boosting   |            0.923 |               0.949 |                0.986 |
| excluding Status and Customer Value | Gradient boosting   |            0.903 |               0.936 |                0.984 |
| all documented predictors           | Random forest       |            0.912 |               0.920 |                0.981 |
| all documented predictors           | XGBoost             |            0.898 |               0.911 |                0.977 |
| excluding Status and Customer Value | Random forest       |            0.879 |               0.907 |                0.981 |
| excluding Status and Customer Value | XGBoost             |            0.863 |               0.887 |                0.973 |
| excluding Status and Customer Value | Logistic regression |            0.731 |               0.781 |                0.933 |
| all documented predictors           | Logistic regression |            0.730 |               0.768 |                0.938 |
| all documented predictors           | Dummy prior         |            0.158 |               0.156 |                0.500 |
| excluding Status and Customer Value | Dummy prior         |            0.158 |               0.156 |                0.500 |

### Final held-out performance

| Metric | Result |
|---|---:|
| ROC-AUC | 0.987 |
| PR-AUC | 0.953 |
| Accuracy | 0.965 |
| Precision | 0.913 |
| Recall | 0.857 |
| Specificity | 0.985 |
| F1 | 0.884 |
| Brier score | 0.027 |
| Confusion counts (TN / FP / FN / TP) | 522 / 8 / 14 / 84 |

![Held-out ROC curve](figures/roc_curve.png)

![Held-out precision–recall curve](figures/precision_recall_curve.png)

![Held-out probability calibration](figures/calibration_curve.png)

![Held-out confusion matrix](figures/confusion_matrix.png)

Calibration is assessed visually and with Brier score; this sample alone does not establish that probabilities will remain calibrated in future customers.

### Global model explanation

Permutation importance is computed on validation data as the drop in PR-AUC when one column is shuffled. Correlated features can share or mask importance, so this is a model diagnostic, not a causal ranking.

| feature                 |   importance_mean |   importance_sd |
|:------------------------|------------------:|----------------:|
| complains               |            0.2231 |          0.0349 |
| frequency_of_use        |            0.2199 |          0.0200 |
| seconds_of_use          |            0.1299 |          0.0219 |
| status                  |            0.1124 |          0.0152 |
| subscription_length     |            0.1097 |          0.0134 |
| call_failure            |            0.0750 |          0.0105 |
| distinct_called_numbers |            0.0420 |          0.0097 |
| age_group               |            0.0364 |          0.0089 |

SHAP summary and values were generated using a permutation explainer on raw feature inputs.

![SHAP summary for the selected model](figures/shap_summary.png)

Permutation importance and SHAP values explain this fitted model's predictions on this sample; neither establishes why customers churn. SHAP is computed by perturbing raw feature values and passing them through the complete fitted preprocessing and prediction pipeline.

## Age-group performance check

Age group is a coarse demographic attribute. This descriptive check shows held-out recall and precision by age group, with small cells flagged by counts. It is not a fairness certification; subgroup sample size, proxy variables, and the absence of protected-class context limit interpretation.

|   age_group |       n |   recorded_churn_rate |   recall |   precision |   mean_predicted_risk |   threshold |
|------------:|--------:|----------------------:|---------:|------------:|----------------------:|------------:|
|       1.000 |  21.000 |                 0.000 |    0.000 |       0.000 |                 0.008 |       0.420 |
|       2.000 | 206.000 |                 0.155 |    0.906 |       0.935 |                 0.154 |       0.420 |
|       3.000 | 291.000 |                 0.179 |    0.827 |       0.878 |                 0.168 |       0.420 |
|       4.000 |  77.000 |                 0.182 |    0.857 |       1.000 |                 0.179 |       0.420 |
|       5.000 |  33.000 |                 0.000 |    0.000 |       0.000 |                 0.018 |       0.420 |

## Customer-value exposure scenarios

The app and `tables/heldout_customer_risk.csv` provide predicted risk with the dataset's `Customer Value` proxy. Expected value-weighted exposure is computed as predicted risk multiplied by that proxy, without asserting currency, revenue, margin, or causal recoverability. Retention response and campaign effectiveness are user-entered hypothetical assumptions. The analysis does not claim intervention uplift.

For one reproducible illustration only, the top **25** highest-risk anonymous held-out examples are assigned an assumed **20% relative churn reduction** and an assumed contact cost of **5 illustrative units per example**. This gives customer-value-proxy exposure of **3,053.2** and expected proxy retained of **610.6**, while the assumed contact cost totals **125.0** illustrative units. The units may not be comparable, so this is not ROI or a recommendation to contact these examples.

## Reproducibility

Run from the project root after installing the pinned `requirements-lock.txt`:

```powershell
.\.venv\Scripts\python.exe scripts\run_analysis.py
```

The random seed is 2026. The raw archive and CSV checksum are recorded in `DATA_SOURCE.md`. Generated metrics, figures, risk output, and the model are written under `reports/` and `models/`.

## Limitations

1. The data is a single, anonymized customer table from one Iranian telecom company, collected over one 12-month period; transport to other markets and periods is unknown.
2. UCI documents feature timing as first-nine-month aggregates and the churn label at month 12, but the underlying construction cannot be independently audited here.
3. No ID means duplicates cannot be resolved and no customer-level retention list can be operationalized.
4. `Status` and `Customer Value` definitions are brief. A sensitivity feature set excludes both; performance differences do not resolve the documentation ambiguity.
5. Customer Value is not verified revenue. No customer revenue, margin, campaign cost, acceptance, or treatment-effect data is supplied.
6. Predictive associations are not causal explanations. Retention targeting requires controlled experiments and human review.
7. The age subgroup comparison is descriptive and not a complete fairness audit.
