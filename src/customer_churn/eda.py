from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu
from statsmodels.stats.multitest import multipletests

TARGET = "churn"
DISPLAY = {
    "call_failure": "Call failures", "complains": "Complaints",
    "subscription_length": "Subscription length", "charge_amount": "Charge amount",
    "seconds_of_use": "Seconds of use", "frequency_of_use": "Call frequency",
    "frequency_of_sms": "SMS frequency", "distinct_called_numbers": "Distinct numbers",
    "age_group": "Age group", "tariff_plan": "Tariff plan", "status": "Status",
    "age": "Age", "customer_value": "Customer value",
}


def churn_summary(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "metric": ["Customers", "Churned", "Retained", "Churn rate"],
        "value": [len(df), int(df[TARGET].sum()), int((df[TARGET] == 0).sum()), df[TARGET].mean()],
    })


def association_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    discrete = ["complains", "tariff_plan", "status", "age_group", "charge_amount"]
    numeric = [c for c in df.columns if c not in discrete + [TARGET]]
    for col in discrete:
        table = pd.crosstab(df[col], df[TARGET])
        stat, p, _, _ = chi2_contingency(table)
        n = table.to_numpy().sum()
        phi = float(np.sqrt(stat / n))
        rates = df.groupby(col, observed=True)[TARGET].mean()
        rows.append({"feature": col, "test": "chi-square association", "effect": phi,
                     "effect_label": "Cramer's V (2-column table)", "p_value": p,
                     "group_0_mean_or_rate": np.nan, "group_1_mean_or_rate": np.nan,
                     "details": "; ".join(f"{k}: {v:.3f}" for k, v in rates.items())})
    for col in numeric:
        churned = df.loc[df[TARGET] == 1, col]
        retained = df.loc[df[TARGET] == 0, col]
        stat, p = mannwhitneyu(churned, retained, alternative="two-sided")
        # Rank-biserial effect: positive means larger values tend to occur in churned group.
        effect = float(2 * stat / (len(churned) * len(retained)) - 1)
        rows.append({"feature": col, "test": "Mann-Whitney U", "effect": effect,
                     "effect_label": "rank-biserial correlation", "p_value": p,
                     "group_0_mean_or_rate": float(retained.median()),
                     "group_1_mean_or_rate": float(churned.median()), "details": "medians"})
    out = pd.DataFrame(rows)
    out["p_adjusted_holm"] = multipletests(out["p_value"], method="holm")[1]
    return out.sort_values("p_adjusted_holm").reset_index(drop=True)


def save_eda_outputs(df: pd.DataFrame, out_dir: str | Path) -> pd.DataFrame:
    out = Path(out_dir)
    figures = out / "figures"
    tables = out / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    churn_summary(df).to_csv(tables / "churn_summary.csv", index=False)
    assoc = association_table(df)
    assoc.to_csv(tables / "churn_associations.csv", index=False)
    df.describe().T.to_csv(tables / "descriptive_statistics.csv")
    sns.set_theme(style="whitegrid", context="talk")

    fig, ax = plt.subplots(figsize=(7, 5))
    rates = df[TARGET].value_counts(normalize=True).sort_index().rename(index={0: "Retained", 1: "Churned"})
    sns.barplot(x=rates.index, y=rates.values * 100, hue=rates.index, legend=False,
                palette=["#3b82f6", "#f97316"], ax=ax)
    ax.set(xlabel="Outcome", ylabel="Customers (%)", title="Churn prevalence")
    fig.tight_layout(); fig.savefig(figures / "churn_prevalence.png", dpi=180); plt.close(fig)

    focus = ["subscription_length", "call_failure", "seconds_of_use", "frequency_of_use",
             "frequency_of_sms", "customer_value"]
    long = df[focus + [TARGET]].melt(id_vars=TARGET, var_name="feature", value_name="value")
    long["feature"] = long["feature"].map(DISPLAY)
    g = sns.catplot(data=long, x=TARGET, y="value", col="feature", col_wrap=3,
                    kind="box", sharey=False, height=3.2, aspect=1.1,
                    showfliers=False, color="#3b82f6")
    g.set_axis_labels("Churn (0 = no, 1 = yes)", "Observed value")
    g.set_titles("{col_name}")
    g.figure.suptitle("Customer characteristics by recorded churn outcome", y=1.03)
    g.figure.savefig(figures / "feature_distributions_by_churn.png", dpi=180, bbox_inches="tight")
    plt.close(g.figure)

    fig, ax = plt.subplots(figsize=(11, 8))
    # Use rank correlations to reduce sensitivity to skewed usage variables.
    corr = df.corr(method="spearman", numeric_only=True)
    sns.heatmap(corr, cmap="vlag", center=0, ax=ax, cbar=True)
    ax.set_title("Spearman associations among numeric fields")
    fig.tight_layout(); fig.savefig(figures / "spearman_correlations.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    rates = df.groupby("age_group", observed=True)[TARGET].agg(["mean", "count"])
    ax.bar(rates.index.astype(str), rates["mean"] * 100, color="#2563eb")
    ax.set(xlabel="Age group (UCI ordinal coding)", ylabel="Recorded churn (%)",
           title="Recorded churn rate by age group")
    for i, (rate, count) in enumerate(zip(rates["mean"], rates["count"])):
        ax.text(i, rate * 100 + 0.8, f"n={count}", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(figures / "churn_by_age_group.png", dpi=180); plt.close(fig)
    return assoc
