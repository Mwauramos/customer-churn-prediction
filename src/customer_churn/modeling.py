from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, precision_recall_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import TARGET, feature_groups

RANDOM_STATE = 2026
PRIMARY_FEATURE_SET = "excluding Status and Customer Value"
FULL_FEATURE_SET = "all documented predictors"
EXCLUDED_SENSITIVITY = ["status", "customer_value"]


def grouped_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Approximate 60/20/20 split without separating identical predictor profiles."""
    y = df[TARGET]
    groups = feature_groups(df)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    trainval_idx, test_idx = next(outer.split(df, y, groups))
    trainval = df.iloc[trainval_idx]
    inner_groups = groups.iloc[trainval_idx]
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE + 1)
    train_rel, val_rel = next(inner.split(trainval, trainval[TARGET], inner_groups))
    return trainval.iloc[train_rel].copy(), trainval.iloc[val_rel].copy(), df.iloc[test_idx].copy()


def make_pipeline(features: list[str], estimator) -> Pipeline:
    if TARGET in features:
        raise ValueError(f"Target column {TARGET!r} cannot be used as a predictor")
    if len(features) != len(set(features)):
        raise ValueError("Predictor list contains duplicate columns")
    pre = ColumnTransformer([("scale", StandardScaler(), features)], remainder="drop")
    return Pipeline([("preprocess", pre), ("model", estimator)])


def _metrics(y_true, prob, threshold=0.5) -> dict:
    pred = (np.asarray(prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "pr_auc": float(average_precision_score(y_true, prob)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, prob)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def _best_f1_threshold(y, p) -> float:
    precision, recall, thresholds = precision_recall_curve(y, p)
    if thresholds.size == 0:
        raise ValueError("Cannot select a threshold without probability values")
    numerator = 2 * precision[:-1] * recall[:-1]
    denominator = precision[:-1] + recall[:-1]
    scores = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    best_score = scores.max()
    # Choose the highest tied threshold to avoid unnecessary positive predictions.
    best = thresholds[np.isclose(scores, best_score, rtol=0, atol=1e-12)]
    return float(best.max())


def _rf_search(features: list[str], cv, random_state: int, n_iter: int = 4) -> RandomizedSearchCV:
    return RandomizedSearchCV(
        make_pipeline(features, _models()["Random forest"]),
        param_distributions={
            "model__n_estimators": [250, 350, 500],
            "model__max_depth": [None, 8, 14],
            "model__min_samples_leaf": [2, 4, 8],
            "model__max_features": ["sqrt", 0.8],
        },
        n_iter=n_iter,
        scoring="average_precision",
        cv=cv,
        random_state=random_state,
        n_jobs=1,
        refit=True,
    )


def _best_candidate_for_feature_set(comparison: pd.DataFrame, feature_set: str) -> pd.Series:
    candidates = comparison[
        (comparison["feature_set"] == feature_set) & (comparison["model"] != "Dummy prior")
    ]
    if candidates.empty:
        raise ValueError(f"No non-baseline model results for feature set {feature_set!r}")
    return candidates.sort_values("validation_pr_auc", ascending=False).iloc[0]


def _cross_validated_pr_auc(
    train: pd.DataFrame,
    features: list[str],
    estimator,
    model_name: str,
    groups: pd.Series,
) -> tuple[list[float], str]:
    """Estimate training performance, nesting RF tuning inside its outer folds."""
    outer_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE + 2)
    scores = []
    if model_name == "Random forest":
        for fold, (tr, va) in enumerate(outer_cv.split(train[features], train[TARGET], groups)):
            inner_cv = StratifiedGroupKFold(
                n_splits=3, shuffle=True, random_state=RANDOM_STATE + 20 + fold
            )
            search = _rf_search(features, inner_cv, random_state=RANDOM_STATE + 30 + fold)
            search.fit(
                train.iloc[tr][features],
                train.iloc[tr][TARGET],
                groups=groups.iloc[tr],
            )
            probabilities = search.predict_proba(train.iloc[va][features])[:, 1]
            scores.append(average_precision_score(train.iloc[va][TARGET], probabilities))
        return scores, "Nested 4-fold outer / 3-fold inner stratified group CV"

    for tr, va in outer_cv.split(train[features], train[TARGET], groups):
        fold_model = make_pipeline(features, clone(estimator))
        fold_model.fit(train.iloc[tr][features], train.iloc[tr][TARGET])
        probabilities = fold_model.predict_proba(train.iloc[va][features])[:, 1]
        scores.append(average_precision_score(train.iloc[va][TARGET], probabilities))
    return scores, "4-fold stratified group CV (fixed hyperparameters)"


def _models():
    models = {
        "Dummy prior": DummyClassifier(strategy="prior"),
        "Logistic regression": LogisticRegression(max_iter=3000, random_state=RANDOM_STATE),
        "Random forest": RandomForestClassifier(n_estimators=350, min_samples_leaf=3,
            class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=1),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=180, max_leaf_nodes=15,
            l2_regularization=1.0, learning_rate=0.06, random_state=RANDOM_STATE),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.9, reg_lambda=2.0, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=1)
    except ImportError:
        pass
    return models


def fit_evaluate(df: pd.DataFrame, out_dir: str | Path) -> dict:
    out = Path(out_dir); models_dir = out.parent / "models"; tables_dir = out / "tables"; figures_dir = out / "figures"
    for path in (models_dir, tables_dir, figures_dir): path.mkdir(parents=True, exist_ok=True)
    train, valid, test = grouped_split(df)
    full_features = [c for c in df.columns if c != TARGET]
    feature_sets = {
        PRIMARY_FEATURE_SET: [c for c in full_features if c not in EXCLUDED_SENSITIVITY],
        FULL_FEATURE_SET: full_features,
    }
    rows, fitted = [], {}
    for feature_label, features in feature_sets.items():
        for model_name, estimator in _models().items():
            pipe = make_pipeline(features, estimator)
            groups = feature_groups(train)
            search_best = None
            cv_scores, cv_method = _cross_validated_pr_auc(
                train, features, estimator, model_name, groups
            )
            if model_name == "Random forest":
                final_cv = StratifiedGroupKFold(
                    n_splits=4, shuffle=True, random_state=RANDOM_STATE + 3
                )
                search = _rf_search(features, final_cv, random_state=RANDOM_STATE)
                search.fit(train[features], train[TARGET], groups=groups)
                pipe = search.best_estimator_
                search_best = {k: (v.item() if hasattr(v, "item") else v)
                               for k, v in search.best_params_.items()}
            else:
                pipe.fit(train[features], train[TARGET])
            val_prob = pipe.predict_proba(valid[features])[:, 1]
            val = _metrics(valid[TARGET], val_prob, 0.5)
            rows.append({"feature_set": feature_label, "model": model_name,
                         "cv_pr_auc_mean": float(np.mean(cv_scores)),
                         "cv_pr_auc_sd": float(np.std(cv_scores, ddof=1)),
                         "cv_method": cv_method,
                         "tuned_parameters": json.dumps(search_best) if search_best else "",
                         **{f"validation_{k}": v for k, v in val.items()}})
            fitted[(feature_label, model_name)] = (pipe, features, val_prob)

    comparison = pd.DataFrame(rows).sort_values("validation_pr_auc", ascending=False)
    comparison.to_csv(tables_dir / "model_comparison.csv", index=False)
    feature_set_results = []
    for feature_label in (PRIMARY_FEATURE_SET, FULL_FEATURE_SET):
        candidate = _best_candidate_for_feature_set(comparison, feature_label)
        candidate_model, candidate_features, candidate_validation_probability = fitted[
            (feature_label, candidate["model"])
        ]
        candidate_threshold = _best_f1_threshold(
            valid[TARGET].to_numpy(), candidate_validation_probability
        )
        candidate_test_probability = candidate_model.predict_proba(test[candidate_features])[:, 1]
        candidate_test_metrics = _metrics(test[TARGET], candidate_test_probability, candidate_threshold)
        feature_set_results.append({
            "feature_set": feature_label,
            "validation_selected_model": candidate["model"],
            "validation_pr_auc": float(candidate["validation_pr_auc"]),
            "decision_threshold_validation_f1": candidate_threshold,
            **{f"test_{name}": value for name, value in candidate_test_metrics.items()},
        })
    feature_set_comparison = pd.DataFrame(feature_set_results)
    feature_set_comparison.to_csv(tables_dir / "feature_set_test_comparison.csv", index=False)

    winner = _best_candidate_for_feature_set(comparison, PRIMARY_FEATURE_SET)
    key = (winner["feature_set"], winner["model"])
    model, features, _ = fitted[key]
    threshold = _best_f1_threshold(valid[TARGET].to_numpy(), fitted[key][2])
    test_prob = model.predict_proba(test[features])[:, 1]
    final_metrics = _metrics(test[TARGET], test_prob, threshold)
    final_metrics_05 = _metrics(test[TARGET], test_prob, 0.5)
    test_rows = test.copy()
    test_rows.insert(0, "record_number", test.index.astype(int))
    test_rows["predicted_churn_probability"] = test_prob
    test_rows["risk_band"] = pd.cut(test_prob, bins=[-0.001, .30, .60, .80, 1.001],
        labels=["Low (under 30%)", "Moderate (30–59%)", "High (60–79%)", "Very high (80%+)"])
    test_rows.to_csv(tables_dir / "heldout_customer_risk.csv", index=False)
    joblib.dump(model, models_dir / "final_model.joblib")
    metadata = {"model": str(winner["model"]), "feature_set": str(winner["feature_set"]),
        "features": features, "decision_threshold_validation_f1": threshold,
        "random_state": RANDOM_STATE, "split_sizes": {"train": len(train), "validation": len(valid), "test": len(test)},
        "test_metrics_at_selected_threshold": final_metrics,
        "test_metrics_at_0_5": final_metrics_05,
        "validation_selection_rule": "highest validation PR-AUC among non-dummy models; ties broken by table order",
        "primary_feature_policy": "exclude Status and Customer Value due their brief definitions; retain all-feature performance as a sensitivity comparison",
        "threshold_rule": "exact validation-set F1 maximum across observed-score thresholds; highest threshold wins ties",
        "split_rule": "stratified group splits on identical predictor profiles"}
    (models_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    pd.DataFrame([{"threshold_rule": "validation max F1", **final_metrics},
                  {"threshold_rule": "fixed 0.50", **final_metrics_05}]).to_csv(tables_dir / "final_test_metrics.csv", index=False)

    importance = permutation_importance(model, valid[features], valid[TARGET], scoring="average_precision",
        n_repeats=15, random_state=RANDOM_STATE, n_jobs=1)
    imp = pd.DataFrame({"feature": features, "importance_mean": importance.importances_mean,
                        "importance_sd": importance.importances_std}).sort_values("importance_mean", ascending=False)
    imp.to_csv(tables_dir / "permutation_importance.csv", index=False)

    from sklearn.calibration import calibration_curve
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay
    fig, ax = plt.subplots(figsize=(8, 5)); RocCurveDisplay.from_predictions(test[TARGET], test_prob, ax=ax)
    ax.set_aspect("auto")
    ax.set_title(f"Held-out ROC curve: {winner['model']}"); fig.tight_layout(); fig.savefig(figures_dir / "roc_curve.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5)); PrecisionRecallDisplay.from_predictions(test[TARGET], test_prob, ax=ax)
    ax.set_aspect("auto")
    ax.set_title(f"Held-out precision–recall curve: {winner['model']}"); fig.tight_layout(); fig.savefig(figures_dir / "precision_recall_curve.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 6)); ConfusionMatrixDisplay.from_predictions(test[TARGET], test_prob >= threshold,
        display_labels=["Retained", "Churned"], cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Held-out confusion matrix at validation threshold {threshold:.2f}"); fig.tight_layout(); fig.savefig(figures_dir / "confusion_matrix.png", dpi=180); plt.close(fig)
    frac_pos, mean_pred = calibration_curve(test[TARGET], test_prob, n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(8, 5)); ax.plot(mean_pred, frac_pos, marker="o", label="Model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed churn fraction", title="Held-out probability calibration"); ax.legend()
    ax.set_aspect("auto")
    fig.tight_layout(); fig.savefig(figures_dir / "calibration_curve.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6)); view = imp.head(12).sort_values("importance_mean")
    ax.barh(view["feature"], view["importance_mean"], xerr=view["importance_sd"], color="#2563eb")
    ax.set(xlabel="Decrease in validation PR-AUC after permutation", title="Global permutation importance (validation set)")
    fig.tight_layout(); fig.savefig(figures_dir / "feature_importance.png", dpi=180); plt.close(fig)

    return {"model": model, "metadata": metadata, "comparison": comparison,
            "feature_set_comparison": feature_set_comparison,
            "importance": imp, "train": train, "validation": valid, "test": test,
            "test_probability": test_prob, "test_rows": test_rows, "threshold": threshold}
