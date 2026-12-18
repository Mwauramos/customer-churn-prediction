from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import precision_score, recall_score

from .data import TARGET, quality_summary, source_sha256
from .eda import DISPLAY, association_table, save_eda_outputs
from .modeling import fit_evaluate


def fairness_table(df: pd.DataFrame, model_result: dict) -> pd.DataFrame:
    test = model_result["test"].copy()
    test["probability"] = model_result["test_probability"]
    threshold = model_result["threshold"]
    test["predicted"] = (test["probability"] >= threshold).astype(int)
    rows = []
    for group, sub in test.groupby("age_group", observed=True):
        if len(sub) < 10:
            continue
        churn_rate = float(sub[TARGET].mean())
        churn_cases = int(sub[TARGET].sum())
        predicted_positive = int(sub["predicted"].sum())
        rows.append({"age_group": int(group), "n": len(sub), "churn_cases": churn_cases,
            "predicted_positive_cases": predicted_positive, "recorded_churn_rate": churn_rate,
            "recall": float(recall_score(sub[TARGET], sub.predicted)) if churn_cases else np.nan,
            "precision": float(precision_score(sub[TARGET], sub.predicted)) if predicted_positive else np.nan,
            "mean_predicted_risk": float(sub.probability.mean()), "threshold": threshold})
    return pd.DataFrame(rows)


def write_report(df: pd.DataFrame, out: Path, quality: dict, associations: pd.DataFrame,
                 result: dict, fairness: pd.DataFrame, shap_status: str) -> None:
    cmp = result["comparison"]
    feature_set_comparison = result["feature_set_comparison"]
    test_m = result["metadata"]["test_metrics_at_selected_threshold"]
    threshold = result["threshold"]
    top = result["importance"].head(8)
    risk = result.get("test_rows")
    if risk is None:
        risk = pd.read_csv(out / "tables" / "heldout_customer_risk.csv")
    top25 = risk.sort_values("predicted_churn_probability", ascending=False).head(min(25, len(risk)))
    proxy_exposure = float((top25["predicted_churn_probability"] * top25["customer_value"]).sum())
    scenario_effect = 0.20
    scenario_contact_cost = 5.0
    scenario = pd.DataFrame([{"anonymous_highest_risk_examples_contacted": len(top25),
        "assumed_contact_cost_per_example_illustrative_units": scenario_contact_cost,
        "assumed_relative_churn_reduction": scenario_effect,
        "expected_customer_value_proxy_exposure": proxy_exposure,
        "expected_customer_value_proxy_retained_under_assumption": proxy_exposure * scenario_effect,
        "illustrative_contact_cost_total": len(top25) * scenario_contact_cost}])
    scenario.to_csv(out / "tables" / "illustrative_retention_scenario.csv", index=False)
    shap_figure = "![SHAP summary for the selected model](figures/shap_summary.png)" if (out / "figures" / "shap_summary.png").exists() else ""
    age_report = fairness.copy()
    for column in ("recall", "precision"):
        age_report[column] = age_report[column].map(
            lambda value: f"{value:.3f}" if pd.notna(value) else "Not estimable"
        )
    age_md = age_report.to_markdown(index=False, floatfmt=".3f") if len(age_report) else "No age groups had sufficient held-out records."
    assoc_md = associations[["feature", "test", "effect", "effect_label", "p_adjusted_holm", "details"]].head(12).to_markdown(index=False, floatfmt=".3g")
    cmp_md = cmp[["feature_set", "model", "cv_pr_auc_mean", "cv_pr_auc_sd", "cv_method",
                  "validation_pr_auc", "validation_roc_auc"]].to_markdown(index=False, floatfmt=".3f")
    feature_set_cmp_md = feature_set_comparison[[
        "feature_set", "validation_selected_model", "validation_pr_auc",
        "test_pr_auc", "test_roc_auc", "test_precision", "test_recall",
        "decision_threshold_validation_f1",
    ]].to_markdown(index=False, floatfmt=".3f")
    top_md = top[["feature", "importance_mean", "importance_sd"]].to_markdown(index=False, floatfmt=".4f")
    rate = df[TARGET].mean()
    markdown = f'''# Customer churn analysis report

## Executive summary

The UCI Iranian Churn file contains **{quality['rows']:,} customer records** and **{quality['columns']} fields**. Recorded churn prevalence is **{rate:.1%}** ({quality['class_counts'].get('1', 0):,} churn labels). UCI describes predictors as months 1–9 aggregates, a months 10–12 planning gap, and churn labels at month 12. Because `Status` and `Customer Value` have only brief definitions, the primary model excludes them; the all-predictor candidate is evaluated separately. This is a single customer-level dataset, so it does not support a true multi-period backtest.

The primary model is **{result['metadata']['model']}**, selected by validation PR-AUC within the conservative feature set **{result['metadata']['feature_set']}**. On the untouched grouped test partition, it achieved PR-AUC **{test_m['pr_auc']:.3f}**, ROC-AUC **{test_m['roc_auc']:.3f}**, recall **{test_m['recall']:.3f}**, precision **{test_m['precision']:.3f}**, and Brier score **{test_m['brier']:.3f}**, at a threshold of **{threshold:.3f}** selected on validation to maximize F1. The all-predictor candidate is reported as a sensitivity comparison. This threshold is a comparison device, not a business optimum; campaign costs and intervention effects are unavailable.

These are associations and predictive estimates, not causal effects. `Customer Value` is a calculated value measure with no audited currency or revenue definition in the dataset documentation; value scenarios must be treated as illustrative exposure proxies.

## Data quality and scope

- Missing cells: **{quality['missing_cells']}**.
- Exact duplicate rows beyond the first: **{quality['exact_duplicate_rows_beyond_first']}**. The source has no customer identifier; identical rows could be distinct customers or duplicate records. All rows are retained, and identical predictor profiles stay together across splits to reduce train/test leakage.
- Unique predictor profiles: **{quality['unique_predictor_profiles']:,}**; profiles with conflicting churn labels: **{quality['profiles_with_conflicting_churn_labels']}**.
- `Charge Amount` values observed: {quality['charge_amount_values']}. UCI describes it as an ordinal charge level with 0 as the lowest and 9 as the highest. Any 10 values are recorded as source anomalies and retained; there is no basis for silently recoding them.
- The downloaded CSV headers contain inconsistent spacing; normalization is applied in memory only. The original CSV remains unchanged.
- SHA-256 of the local raw CSV: `{source_sha256()}`.

## Exploratory findings

This is an exploratory analysis; tests were not pre-registered. The table below reports unadjusted association tests with Holm-adjusted p-values across the tested features. Statistical significance is not evidence of causation; the dataset is observational and some group sizes are small. Numeric comparisons use Mann–Whitney tests and rank-biserial effects; discrete-coded fields use chi-square tests and Cramer's V.

{assoc_md}

Multiple-comparison-adjusted EDA output is in `tables/churn_associations.csv`. Figures are in `figures/`.

![Churn prevalence](figures/churn_prevalence.png)

![Feature distributions by recorded churn outcome](figures/feature_distributions_by_churn.png)

![Spearman associations among numeric fields](figures/spearman_correlations.png)

![Recorded churn rate by age group](figures/churn_by_age_group.png)

## Modeling and evaluation

Splits are approximately 60/20/20 and stratified by target while grouped by identical predictor profiles. All preprocessing is fit inside training pipelines. Fixed-hyperparameter candidates use four-fold stratified group cross-validation on the training split. Random Forest hyperparameter tuning uses nested cross-validation (four outer folds and three inner folds) for its reported training CV estimate; the final Random Forest candidate is tuned separately on the complete training split. Validation PR-AUC selects each feature-set candidate, and validation F1 selects its demonstration threshold. The held-out test partition is reported for both feature-set candidates and does not choose the primary feature policy.

The primary feature policy excludes `Status` and `Customer Value` because their field-level definitions are brief and `Customer Value` is not documented as verified revenue. UCI states that non-target attributes aggregate the first nine months, but that broad timing statement does not validate the detailed construction of either field. The all-predictor model remains visible as a sensitivity comparison.

### Model comparison

{cmp_md}

### Primary and all-predictor comparison

Each row is the top validation-PR-AUC model within that feature set. Both thresholds are selected on validation data; test results are reported for sensitivity, not used to choose the primary feature policy.

{feature_set_cmp_md}

### Final held-out performance

| Metric | Result |
|---|---:|
| ROC-AUC | {test_m['roc_auc']:.3f} |
| PR-AUC | {test_m['pr_auc']:.3f} |
| Accuracy | {test_m['accuracy']:.3f} |
| Precision | {test_m['precision']:.3f} |
| Recall | {test_m['recall']:.3f} |
| Specificity | {test_m['specificity']:.3f} |
| F1 | {test_m['f1']:.3f} |
| Brier score | {test_m['brier']:.3f} |
| Confusion counts (TN / FP / FN / TP) | {test_m['tn']} / {test_m['fp']} / {test_m['fn']} / {test_m['tp']} |

![Held-out ROC curve](figures/roc_curve.png)

![Held-out precision–recall curve](figures/precision_recall_curve.png)

![Held-out probability calibration](figures/calibration_curve.png)

![Held-out confusion matrix](figures/confusion_matrix.png)

Calibration is assessed visually and with Brier score; this sample alone does not establish that probabilities will remain calibrated in future customers.

### Global model explanation

Permutation importance is computed on validation data as the drop in PR-AUC when one column is shuffled. Correlated features can share or mask importance, so this is a model diagnostic, not a causal ranking.

{top_md}

{shap_status}

{shap_figure}

Permutation importance and SHAP values explain this fitted model's predictions on this sample; neither establishes why customers churn. SHAP is computed by perturbing raw feature values and passing them through the complete fitted preprocessing and prediction pipeline.

## Age-group performance check

Age group is a coarse demographic attribute. This descriptive check shows held-out recall and precision by age group, with class counts shown. Recall is not estimable for groups with no churn cases; precision is not estimable for groups with no predicted churn cases. Zero-event and small groups do not support fairness conclusions. This is not a fairness certification; subgroup sample size, proxy variables, and the absence of protected-class context limit interpretation.

{age_md}

## Customer-value exposure scenarios

The app and `tables/heldout_customer_risk.csv` provide predicted risk with the dataset's `Customer Value` proxy. Expected value-weighted exposure is computed as predicted risk multiplied by that proxy, without asserting currency, revenue, margin, or causal recoverability. Retention response and campaign effectiveness are user-entered hypothetical assumptions. The analysis does not claim intervention uplift.

For one reproducible illustration only, the top **{len(top25)}** highest-risk anonymous held-out examples are assigned an assumed **20% relative churn reduction** and an assumed contact cost of **5 illustrative units per example**. This gives customer-value-proxy exposure of **{proxy_exposure:,.1f}** and expected proxy retained of **{proxy_exposure * scenario_effect:,.1f}**, while the assumed contact cost totals **{len(top25) * scenario_contact_cost:,.1f}** illustrative units. The units may not be comparable, so this is not ROI or a recommendation to contact these examples.

## Reproducibility

Run from the project root after installing the pinned `requirements-lock.txt`:

```powershell
.\\.venv\\Scripts\\python.exe scripts\\run_analysis.py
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
'''
    (out / "analysis_report.md").write_text(markdown, encoding="utf-8")


def run_all(root: str | Path) -> dict:
    from .data import load_data, validate_data
    root = Path(root)
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    df = load_data(root / "data" / "raw" / "Customer Churn.csv")
    validate_data(df)
    quality = quality_summary(df)
    (reports / "tables").mkdir(parents=True, exist_ok=True)
    (reports / "tables" / "data_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    associations = save_eda_outputs(df, reports)
    model_result = fit_evaluate(df, reports)
    fairness = fairness_table(df, model_result)
    fairness.to_csv(reports / "tables" / "age_group_performance.csv", index=False)
    shap_summary = reports / "figures" / "shap_summary.png"
    shap_values_path = reports / "tables" / "shap_values.csv"
    shap_status_path = reports / "tables" / "shap_status.txt"
    for stale in (shap_summary, shap_values_path, shap_status_path):
        stale.unlink(missing_ok=True)
    shap_status = "SHAP summary and values were generated using a permutation explainer on raw feature inputs."
    try:
        import shap
        import matplotlib.pyplot as plt
        features = model_result["metadata"]["features"]
        background = model_result["train"][features].sample(min(100, len(model_result["train"])), random_state=2026)
        test_frame = model_result["test"][features].sample(min(100, len(model_result["test"])), random_state=2026)
        def predict_probability(values):
            frame = pd.DataFrame(values, columns=features)
            return model_result["model"].predict_proba(frame)[:, 1]
        masker = shap.maskers.Independent(background.to_numpy())
        explainer = shap.Explainer(predict_probability, masker, algorithm="permutation", feature_names=features)
        values = explainer(test_frame.to_numpy(), max_evals=2 * len(features) + 1)
        predictions = predict_probability(test_frame.to_numpy())
        shap_values = np.asarray(values.values)
        base_values = np.asarray(values.base_values)
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, -1]
            if base_values.ndim == 2:
                base_values = base_values[:, -1]
        base_values = np.broadcast_to(base_values.reshape(-1) if base_values.ndim else base_values,
                                      predictions.shape)
        additivity_error = np.abs(base_values + shap_values.sum(axis=1) - predictions)
        max_additivity_error = float(additivity_error.max())
        if not np.allclose(base_values + shap_values.sum(axis=1), predictions, atol=1e-5, rtol=1e-4):
            raise ValueError(f"SHAP local-additivity check failed (max absolute error {max_additivity_error:.3g})")
        shap_status = (
            "SHAP summary and values were generated using a permutation explainer on raw feature inputs. "
            f"Local additivity was checked; maximum absolute residual was {max_additivity_error:.2e}."
        )
        shap.plots.beeswarm(values, max_display=min(12, len(features)), show=False)
        plt.gcf().tight_layout(); plt.gcf().savefig(reports / "figures" / "shap_summary.png", dpi=180, bbox_inches="tight"); plt.close()
        vals = np.asarray(values.values)
        if vals.ndim == 3: vals = vals[:, :, -1]
        shap_df = pd.DataFrame(vals, columns=features)
        shap_df.insert(0, "record_number", test_frame.index.astype(int))
        shap_df.to_csv(reports / "tables" / "shap_values.csv", index=False)
    except Exception as exc:
        shap_summary.unlink(missing_ok=True)
        shap_values_path.unlink(missing_ok=True)
        shap_status = f"SHAP generation failed ({type(exc).__name__}: {exc}); no SHAP outputs are included. Validation permutation importance is available instead."
        shap_status_path.write_text(shap_status + "\n", encoding="utf-8")
    write_report(df, reports, quality, associations, model_result, fairness, shap_status)
    return {"quality": quality, "model": model_result["metadata"], "report": reports / "analysis_report.md"}
