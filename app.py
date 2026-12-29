from pathlib import Path
import json
import sys

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from customer_churn.data import load_data

MODEL_PATH = ROOT / "models" / "final_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"
REPORTS = ROOT / "reports"

st.set_page_config(page_title="Customer Churn Risk Analytics", page_icon="📊", layout="wide")
st.caption("CUSTOMER RETENTION  /  UCI IRANIAN CHURN")
st.title("Which customers are likely to leave?")
st.write("Compare model performance or open the risk demo to explore an anonymous customer example.")
st.caption("One historical dataset. Scores cannot identify customers, establish causes or show how much revenue a retention campaign would save.")

if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error("Model outputs are missing. From the project root, run: .venv\\Scripts\\python.exe scripts\\run_analysis.py")
    st.stop()

model = joblib.load(MODEL_PATH)
metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
comparison = pd.read_csv(REPORTS / "tables" / "model_comparison.csv")
feature_set_comparison = pd.read_csv(REPORTS / "tables" / "feature_set_test_comparison.csv")
test_metrics = pd.read_csv(REPORTS / "tables" / "final_test_metrics.csv")
risk = pd.read_csv(REPORTS / "tables" / "heldout_customer_risk.csv")
df = load_data(ROOT / "data" / "raw" / "Customer Churn.csv")
features = metadata["features"]
selected = test_metrics.iloc[0]

overview, performance, risk_page, explain = st.tabs(["Overview", "Models", "Risk demo", "Drivers & limits"])
with overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{len(df):,}")
    c2.metric("Recorded churn", f"{df.churn.mean():.1%}")
    c3.metric("Held-out PR-AUC", f"{selected.pr_auc:.3f}")
    c4.metric("Held-out recall", f"{selected.recall:.1%}")
    st.subheader("Churn prevalence")
    st.image(str(REPORTS / "figures" / "churn_prevalence.png"), width=650,
             alt="Recorded churn is a minority outcome in this 3,150-row dataset.")
    st.markdown("The publisher describes predictors as first-nine-month aggregates and the churn label at month 12, with a three-month planning gap. This file has no dates or customer ID, so it cannot support a genuine time-based backtest or operational outreach list.")

with performance:
    st.subheader("Validation model comparison")
    st.dataframe(
        comparison[["feature_set", "model", "cv_pr_auc_mean", "cv_pr_auc_sd", "cv_method",
                    "validation_pr_auc", "validation_roc_auc"]],
        width="stretch", hide_index=True,
        alt="Training cross-validation and validation scores for each model and feature set.",
    )
    st.subheader("Primary model and all-feature sensitivity")
    sensitivity_view = feature_set_comparison[[
        "feature_set", "validation_selected_model", "validation_pr_auc", "test_pr_auc",
        "test_roc_auc", "test_precision", "test_recall", "decision_threshold_validation_f1",
    ]].rename(columns={
        "feature_set": "Feature set",
        "validation_selected_model": "Selected model",
        "validation_pr_auc": "Validation PR-AUC",
        "test_pr_auc": "Test PR-AUC",
        "test_roc_auc": "Test ROC-AUC",
        "test_precision": "Test precision",
        "test_recall": "Test recall",
        "decision_threshold_validation_f1": "Validation threshold",
    })
    st.dataframe(
        sensitivity_view, width="stretch", hide_index=True,
        alt="Held-out comparison of the conservative primary feature set and the all-predictor sensitivity candidate.",
    )
    col1, col2 = st.columns(2)
    with col1:
        st.image(str(REPORTS / "figures" / "roc_curve.png"), caption="Held-out ROC curve", width=420,
                 alt="The selected model's true-positive rate rises quickly as the false-positive rate increases.")
    with col2:
        st.image(str(REPORTS / "figures" / "precision_recall_curve.png"),
                 caption="Held-out precision–recall curve", width=420,
                 alt="Held-out precision compared with recall across decision thresholds.")
    st.image(str(REPORTS / "figures" / "calibration_curve.png"),
             caption="Held-out calibration check; see Brier score in report", width=450,
             alt="Observed churn fractions compared with predicted probabilities; the diagonal indicates perfect calibration.")
    st.dataframe(test_metrics, width="stretch", hide_index=True,
                 alt="Primary model metrics at the validation-selected and fixed 0.50 thresholds.")
    st.caption(f"Final model: {metadata['model']} · {metadata['feature_set']} · validation-selected threshold {metadata['decision_threshold_validation_f1']:.2f}. The threshold is not a business optimum.")

with risk_page:
    st.subheader("Try a hypothetical profile")
    st.caption("This form is for hypothetical, non-identifying examples only. Inputs are scored locally; the probability is illustrative, not a customer decision or retention recommendation.")
    code_labels = {
        "complains": {0: "No complaint recorded", 1: "Complaint recorded"},
        "tariff_plan": {1: "Plan 1 · pay-as-you-go", 2: "Plan 2 · contractual"},
        "status": {1: "Active (code 1)", 2: "Non-active (code 2)"},
        "age_group": {code: f"Age group {code}" for code in sorted(df["age_group"].unique())},
    }
    with st.form("hypothetical_customer_profile"):
        input_values = {}
        input_columns = st.columns(3)
        for index, feature in enumerate(features):
            values = df[feature]
            with input_columns[index % len(input_columns)]:
                if feature in code_labels:
                    options = sorted(code_labels[feature])
                    input_values[feature] = st.selectbox(
                        feature.replace("_", " ").title(),
                        options,
                        format_func=lambda value, labels=code_labels[feature]: labels[value],
                    )
                else:
                    minimum = values.min().item()
                    maximum = values.max().item()
                    default = values.median().item()
                    if pd.api.types.is_integer_dtype(values.dtype):
                        minimum, maximum, default = int(minimum), int(maximum), int(round(default))
                        step = 1
                    else:
                        minimum, maximum, default = float(minimum), float(maximum), float(default)
                        step = max((maximum - minimum) / 100, 0.01)
                    input_values[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        min_value=minimum,
                        max_value=maximum,
                        value=default,
                        step=step,
                        help=f"Keep within the observed dataset range ({minimum} to {maximum}).",
                    )
        submitted = st.form_submit_button("Estimate illustrative risk")
    if submitted:
        hypothetical = pd.DataFrame([input_values], columns=features)
        probability = float(model.predict_proba(hypothetical)[0, 1])
        risk_band = "Very high" if probability >= .8 else "High" if probability >= .6 else "Moderate" if probability >= .3 else "Low"
        col1, col2 = st.columns(2)
        col1.metric("Estimated churn probability", f"{probability:.1%}")
        col2.metric("Illustrative risk band", risk_band)
        st.caption("This estimate reflects patterns in one historical dataset. It is not validated for real customers or current telecom operations.")

    st.divider()
    st.subheader("Illustrative sample assessment")
    st.caption("Rows are anonymous examples from the held-out partition, not identified customers or a live retention queue.")
    row_number = st.selectbox("Choose anonymous held-out example", risk.record_number.astype(int).tolist())
    row = risk.loc[risk.record_number == row_number].iloc[0]
    values = row[features].to_frame().T
    probability = float(model.predict_proba(values)[0, 1])
    left, right = st.columns([1, 2])
    with left:
        st.metric("Selected example's estimated churn probability", f"{probability:.1%}")
        st.write("Illustrative band:", "Very high" if probability >= .8 else "High" if probability >= .6 else "Moderate" if probability >= .3 else "Low")
    with right:
        st.dataframe(values.T.rename(columns={values.index[0]: "Value"}), width="stretch",
                     alt="Inputs for the selected anonymous held-out example.")
    st.subheader("Hypothetical retention scenario")
    a, b = st.columns(2)
    with a: intervention_effect = st.slider("Assumed reduction in churn among contacted customers", 0, 100, 20, format="%d%%") / 100
    with b: contact_cost = st.number_input("Assumed cost per contact (illustrative units)", min_value=0.0, value=5.0, step=1.0)
    n_contact = st.slider("Number of highest-risk held-out examples to contact", 1, min(100, len(risk)), min(25, len(risk)))
    selected_rows = risk.sort_values("predicted_churn_probability", ascending=False).head(n_contact)
    proxy_exposure = float((selected_rows.predicted_churn_probability * selected_rows.customer_value).sum())
    expected_proxy_retained = proxy_exposure * intervention_effect
    st.metric("Expected retained customer-value proxy under assumptions", f"{expected_proxy_retained:,.1f}")
    st.caption(f"Scenario contact cost total: {n_contact * contact_cost:,.1f}. Customer Value has no documented currency or revenue definition, and the assumed treatment effect is hypothetical. The scenario is not ROI or realized revenue.")

with explain:
    st.subheader("Global validation-set permutation importance")
    st.image(str(REPORTS / "figures" / "feature_importance.png"), width=650,
             alt="Validation permutation importance for the primary model; larger decreases indicate greater model reliance.")
    shap_path = REPORTS / "figures" / "shap_summary.png"
    if shap_path.exists():
        st.image(str(shap_path), caption="SHAP summary on a sample of held-out records", width=650,
                 alt="SHAP values summarize how primary-model feature values contribute to predictions on sampled records.")
    age_path = REPORTS / "tables" / "age_group_performance.csv"
    st.subheader("Descriptive age-group performance")
    st.dataframe(pd.read_csv(age_path), width="stretch", hide_index=True,
                 alt="Held-out model metrics and class counts by age group.")
    st.caption("Recall is not estimable for groups with no churn cases; precision is not estimable for groups with no predicted churn. Small and zero-event groups do not support fairness conclusions.")
    st.markdown("Age group is coarse and subgroup sizes vary. This is not a fairness certification. Correlated fields can distribute or mask feature importance. Predictive feature explanations do not prove causality.")
    st.markdown("Full methodology, data-quality findings, limitations and reproducibility instructions: `reports/analysis_report.md`.")
