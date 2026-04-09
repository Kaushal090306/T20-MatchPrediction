"""
ML Models 1 & 2:
  Model 1: Match Outcome Prediction (XGBoost Classification)
  Model 2: Score Prediction (LightGBM Regression)
"""

import json
import os
import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from lightgbm import LGBMRegressor
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from xgboost import XGBClassifier

sys.path.append(os.path.dirname(__file__))
from features import build_match_features, load_matches_and_deliveries, normalize_gender_value  # noqa: E402

load_dotenv()

# Resolve models/ and results/ relative to repo root (two levels above src/ml/).
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
MODELS_DIR = os.path.join(_ROOT, "models")
RESULTS_DIR = os.path.join(_ROOT, "results")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

metrics_log: dict = {}


def _resolve_scope(gender: str | None) -> tuple[str, str]:
    scope = normalize_gender_value(gender, default="all")
    suffix = f"_{scope}" if scope in {"male", "female"} else ""
    return scope, suffix


def _metrics_key(base_key: str, scope: str) -> str:
    return base_key if scope == "all" else f"{base_key}_{scope}"


def _safe_round(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def _feature_correlation_report(df: pd.DataFrame, feature_cols: list[str], target_col: str) -> dict[str, Any]:
    """Build compact feature-correlation diagnostics for model explainability."""
    if df.empty:
        return {"targetCorrelations": [], "topFeaturePairs": []}

    corr_input = df[feature_cols + [target_col]].copy()
    corr = corr_input.corr(numeric_only=True).fillna(0.0)

    target_corr_series = (
        corr[target_col]
        .drop(labels=[target_col], errors="ignore")
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    target_correlations = [
        {"feature": str(feature), "correlation": _safe_round(value)}
        for feature, value in target_corr_series.items()
    ]

    feat_corr = corr[feature_cols].copy()
    abs_pairs = feat_corr.abs()
    mask = np.triu(np.ones(abs_pairs.shape), k=1).astype(bool)
    pair_series = abs_pairs.where(mask).stack().sort_values(ascending=False).head(10)

    top_pairs = []
    for (feature_a, feature_b), corr_value in pair_series.items():
        signed_corr = float(feat_corr.loc[feature_a, feature_b])
        top_pairs.append(
            {
                "featureA": str(feature_a),
                "featureB": str(feature_b),
                "absCorrelation": _safe_round(corr_value),
                "correlation": _safe_round(signed_corr),
            }
        )

    return {
        "targetCorrelations": target_correlations,
        "topFeaturePairs": top_pairs,
    }


def _optimize_binary_threshold(y_true: pd.Series, y_proba: np.ndarray) -> tuple[float, dict[str, float]]:
    """Pick probability threshold that balances weighted F1 with positive-class recall."""
    if len(y_true) == 0:
        return 0.5, {"weightedF1": 0.0, "precision": 0.0, "recall": 0.0}

    best_threshold = 0.50
    best_meta = {"weightedF1": -1.0, "precision": 0.0, "recall": 0.0}
    best_score = -1.0

    for threshold in np.arange(0.35, 0.66, 0.01):
        y_pred = (y_proba >= threshold).astype(int)
        weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)

        # Prioritize robust weighted F1 while still rewarding minority-class recall.
        objective = (0.75 * weighted_f1) + (0.25 * recall)
        if objective > best_score:
            best_score = objective
            best_threshold = float(threshold)
            best_meta = {
                "weightedF1": round(float(weighted_f1), 4),
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
            }

    return round(best_threshold, 3), best_meta


def _classification_metrics(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray) -> dict[str, Any]:
    """Compute a richer evaluation matrix for classification models."""
    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred) * 100), 2),
        "precision": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0) * 100), 2),
        "recall": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0) * 100), 2),
        "f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100), 2),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred) * 100), 2),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }

    try:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_proba) * 100), 2)
    except Exception:
        metrics["roc_auc"] = None

    try:
        metrics["pr_auc"] = round(float(average_precision_score(y_true, y_proba) * 100), 2)
    except Exception:
        metrics["pr_auc"] = None

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Team2 Wins", "Team1 Wins"],
        zero_division=0,
        output_dict=True,
    )
    metrics["per_class"] = {
        "team2_wins": {
            "precision": round(float(report.get("Team2 Wins", {}).get("precision", 0.0) * 100), 2),
            "recall": round(float(report.get("Team2 Wins", {}).get("recall", 0.0) * 100), 2),
            "f1": round(float(report.get("Team2 Wins", {}).get("f1-score", 0.0) * 100), 2),
        },
        "team1_wins": {
            "precision": round(float(report.get("Team1 Wins", {}).get("precision", 0.0) * 100), 2),
            "recall": round(float(report.get("Team1 Wins", {}).get("recall", 0.0) * 100), 2),
            "f1": round(float(report.get("Team1 Wins", {}).get("f1-score", 0.0) * 100), 2),
        },
    }
    return metrics


def _regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute richer regression evaluation metrics beyond RMSE/MAE."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6))) * 100)
    med_ae = float(np.median(np.abs(y_true - y_pred)))
    abs_err = np.abs(y_true - y_pred)

    return {
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "r2": round(r2, 4),
        "mape": round(mape, 2),
        "median_ae": round(med_ae, 2),
        "within_5_runs_pct": round(float((abs_err <= 5).mean() * 100), 2),
        "within_10_runs_pct": round(float((abs_err <= 10).mean() * 100), 2),
    }


# -- MODEL 1: MATCH OUTCOME CLASSIFICATION ---------------------------
def train_match_outcome_model(gender: str | None = None):
    scope, suffix = _resolve_scope(gender)
    print("\n" + "=" * 55)
    print(f"🤖 MODEL 1: Match Outcome Prediction (XGBoost) [{scope.upper()}]")
    print("=" * 55)

    df = build_match_features(gender=scope if scope != "all" else None, strict_gender=scope in {"male", "female"})
    if df.empty:
        raise ValueError(f"No training rows found for scope '{scope}'")

    FEATURE_COLS = [
        "run_rate_diff", "six_rate_diff", "four_rate_diff",
        "pp_run_rate_diff", "death_run_rate_diff",
        "wicket_rate_diff", "death_wkt_rate_diff", "economy_diff",
        "win_rate_t1", "win_rate_t2", "win_rate_diff",
        "toss_team1", "toss_bat_first", "toss_advantage", "is_knockout",
    ]

    X = df[FEATURE_COLS].fillna(0)
    y = df["target"].astype(int)

    print(f"  Dataset: {len(X)} matches | Class balance: {y.mean():.2f}")

    if y.nunique() < 2:
        raise ValueError(f"Not enough class diversity to train match model for scope '{scope}'")

    stratify_y = y if y.value_counts().min() >= 2 else None
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_y,
    )

    stratify_train = y_train_val if y_train_val.value_counts().min() >= 2 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        random_state=42,
        stratify=stratify_train,
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = max(1.0, float(neg_count) / max(pos_count, 1))

    base_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
        tree_method="hist",
    )

    param_space = {
        "n_estimators": [160, 220, 300, 380],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.02, 0.04, 0.06, 0.08],
        "subsample": [0.75, 0.85, 0.95],
        "colsample_bytree": [0.75, 0.85, 0.95],
        "min_child_weight": [1, 2, 3, 4],
        "reg_lambda": [0.8, 1.2, 1.8, 2.5],
        "scale_pos_weight": [scale_pos_weight],
    }

    min_class_count = int(y_train.value_counts().min())
    cv_folds = min(5, min_class_count)
    if cv_folds < 2:
        raise ValueError(f"Insufficient class diversity for CV tuning in scope '{scope}'")

    tuner = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_space,
        n_iter=24,
        scoring="f1_weighted",
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42),
        random_state=42,
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    tuner.fit(X_train, y_train)

    best_params = tuner.best_params_
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
        tree_method="hist",
        **best_params,
    )
    model.fit(X_train_val, y_train_val, eval_set=[(X_test, y_test)], verbose=False)

    val_proba = tuner.best_estimator_.predict_proba(X_val)[:, 1]
    best_threshold, threshold_meta = _optimize_binary_threshold(y_val, val_proba)

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= best_threshold).astype(int)
    eval_metrics = _classification_metrics(y_test, y_pred, y_proba)

    cv_scores = np.array([])
    all_min_class_count = int(y.value_counts().min())
    all_cv_folds = min(5, all_min_class_count)
    if all_cv_folds >= 2:
        cv_scores = cross_val_score(
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=42,
                verbosity=0,
                tree_method="hist",
                **best_params,
            ),
            X,
            y,
            cv=StratifiedKFold(n_splits=all_cv_folds, shuffle=True, random_state=42),
            scoring="f1_weighted",
            n_jobs=-1,
        )

    print(f"\n  📊 TEST METRICS:")
    print(f"     Accuracy         : {eval_metrics['accuracy']}%")
    print(f"     Precision        : {eval_metrics['precision']}%")
    print(f"     Recall           : {eval_metrics['recall']}%")
    print(f"     F1 Score         : {eval_metrics['f1']}%")
    print(f"     Balanced Accuracy: {eval_metrics['balanced_accuracy']}%")
    roc_auc_text = f"{eval_metrics['roc_auc']}%" if eval_metrics["roc_auc"] is not None else "N/A"
    pr_auc_text = f"{eval_metrics['pr_auc']}%" if eval_metrics["pr_auc"] is not None else "N/A"
    print(f"     ROC-AUC          : {roc_auc_text}")
    print(f"     PR-AUC           : {pr_auc_text}")
    print(f"     Best Threshold   : {best_threshold}")
    if cv_scores.size:
        print(f"     CV F1    : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    else:
        print("     CV F1    : N/A")
    print(
        f"\n{classification_report(y_test, y_pred, labels=[0, 1], target_names=['Team2 Wins', 'Team1 Wins'], zero_division=0)}"
    )

    fi = pd.DataFrame({"Feature": FEATURE_COLS, "Importance": model.feature_importances_}).sort_values(
        "Importance", ascending=False
    )
    corr_report = _feature_correlation_report(df, FEATURE_COLS, "target")

    print("  🔍 Top 5 Features:")
    print(fi.head(5).to_string(index=False))

    model_filename = f"match_outcome_xgb{suffix}.pkl"
    with open(os.path.join(MODELS_DIR, model_filename), "wb") as f:
        pickle.dump(
            {
                "model": model,
                "features": FEATURE_COLS,
                "decision_threshold": best_threshold,
                "validation_threshold_metrics": threshold_meta,
                "best_params": best_params,
            },
            f,
        )

    metrics_log[_metrics_key("match_outcome", scope)] = {
        "accuracy": eval_metrics["accuracy"],
        "precision": eval_metrics["precision"],
        "recall": eval_metrics["recall"],
        "f1": eval_metrics["f1"],
        "balanced_accuracy": eval_metrics["balanced_accuracy"],
        "roc_auc": eval_metrics["roc_auc"],
        "pr_auc": eval_metrics["pr_auc"],
        "decision_threshold": best_threshold,
        "confusion_matrix": eval_metrics["confusion_matrix"],
        "cv_f1": round(float(cv_scores.mean()) * 100, 2) if cv_scores.size else None,
        "top_features": fi.head(5)["Feature"].tolist(),
        "best_params": {key: (float(value) if isinstance(value, np.floating) else int(value) if isinstance(value, np.integer) else value) for key, value in best_params.items()},
        "per_class": eval_metrics["per_class"],
        "correlation": corr_report,
        "scope": scope,
    }
    print(f"  ✅ Saved → models/{model_filename}")
    return model, FEATURE_COLS


# -- MODEL 2: SCORE PREDICTION (REGRESSION) -------------------------
def train_score_model(gender: str | None = None):
    scope, suffix = _resolve_scope(gender)
    print("\n" + "=" * 55)
    print(f"📈 MODEL 2: Score Prediction (LightGBM Regression) [{scope.upper()}]")
    print("=" * 55)

    matches, deliveries = load_matches_and_deliveries(
        gender=scope if scope != "all" else None,
        strict_gender=scope in {"male", "female"},
    )
    if deliveries.empty or matches.empty:
        raise ValueError(f"No deliveries available to train score model for scope '{scope}'")

    innings = (
        deliveries.groupby(["match_id", "batting_team"])
        .agg(
            total_runs=("total_runs", "sum"),
            total_balls=("total_runs", "count"),
            wickets_lost=("is_wicket", "sum"),
            sixes=("batsman_runs", lambda x: (x == 6).sum()),
            fours=("batsman_runs", lambda x: (x == 4).sum()),
            pp_runs=("total_runs", lambda x: x.iloc[: min(36, len(x))].sum()),
        )
        .reset_index()
    )

    innings["run_rate"] = (innings["total_runs"] / (innings["total_balls"] / 6).replace(0, 1)).round(2)
    innings["pp_run_rate"] = (innings["pp_runs"] / 6).round(2)
    innings["boundary_pct"] = (
        (innings["sixes"] + innings["fours"]) / innings["total_balls"].replace(0, 1)
    ).round(4)

    innings = innings[innings["total_runs"] > 50]

    FEATURES = ["total_balls", "wickets_lost", "sixes", "fours", "pp_runs", "pp_run_rate", "boundary_pct"]
    TARGET = "total_runs"

    X = innings[FEATURES].fillna(0)
    y = innings[TARGET].astype(float)

    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42)

    base_model = LGBMRegressor(random_state=42, verbose=-1, n_jobs=1)
    param_space = {
        "n_estimators": [220, 300, 380, 460],
        "max_depth": [4, 5, 6, 7, -1],
        "learning_rate": [0.02, 0.04, 0.06, 0.08],
        "num_leaves": [24, 31, 40, 55, 70],
        "subsample": [0.75, 0.85, 0.95],
        "colsample_bytree": [0.75, 0.85, 0.95],
        "min_child_samples": [8, 14, 20, 30],
        "reg_lambda": [0.0, 0.3, 0.8, 1.2],
    }

    tuner = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_space,
        n_iter=10,
        scoring="neg_root_mean_squared_error",
        cv=KFold(n_splits=3, shuffle=True, random_state=42),
        random_state=42,
        n_jobs=1,
        refit=True,
        verbose=0,
    )
    tuner.fit(X_train, y_train)

    best_params = tuner.best_params_
    model = LGBMRegressor(random_state=42, verbose=-1, n_jobs=1, **best_params)
    model.fit(X_train_val, y_train_val)

    y_val_pred = model.predict(X_val)
    val_metrics = _regression_metrics(y_val, y_val_pred)

    y_pred = model.predict(X_test)
    eval_metrics = _regression_metrics(y_test, y_pred)

    residuals = (y_test - y_pred).astype(float)
    residual_std = float(np.std(residuals)) if len(residuals) else 0.0
    residual_p10, residual_p90 = (0.0, 0.0)
    if len(residuals):
        residual_p10, residual_p90 = np.percentile(residuals, [10, 90])

    corr_report = _feature_correlation_report(innings, FEATURES, TARGET)

    print(f"\n  📊 TEST METRICS:")
    print(f"     RMSE : {eval_metrics['rmse']} runs")
    print(f"     MAE  : {eval_metrics['mae']} runs")
    print(f"     R²   : {eval_metrics['r2']}")
    print(f"     MAPE : {eval_metrics['mape']}%")
    print(f"     MedAE: {eval_metrics['median_ae']} runs")
    print(f"     <=5r : {eval_metrics['within_5_runs_pct']}% | <=10r: {eval_metrics['within_10_runs_pct']}%")
    print(f"     CV RMSE: {abs(tuner.best_score_):.2f} runs")

    model_filename = f"score_predictor_lgbm{suffix}.pkl"
    with open(os.path.join(MODELS_DIR, model_filename), "wb") as f:
        pickle.dump(
            {
                "model": model,
                "features": FEATURES,
                "best_params": best_params,
                "prediction_interval": {
                    "residual_std": round(residual_std, 3),
                    "residual_p10": round(float(residual_p10), 3),
                    "residual_p90": round(float(residual_p90), 3),
                },
            },
            f,
        )

    metrics_log[_metrics_key("score_prediction", scope)] = {
        **eval_metrics,
        "validation": val_metrics,
        "cv_rmse": round(abs(float(tuner.best_score_)), 2),
        "best_params": {key: (float(value) if isinstance(value, np.floating) else int(value) if isinstance(value, np.integer) else value) for key, value in best_params.items()},
        "correlation": corr_report,
        "prediction_interval": {
            "residual_std": round(residual_std, 3),
            "residual_p10": round(float(residual_p10), 3),
            "residual_p90": round(float(residual_p90), 3),
        },
        "scope": scope,
    }
    print(f"  ✅ Saved → models/{model_filename}")
    return model, FEATURES


if __name__ == "__main__":
    for model_scope in ["male", "female", None]:
        train_match_outcome_model(model_scope)
        train_score_model(model_scope)
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics_log, f, indent=2)
    print("\n💾 All metrics saved → results/metrics.json")
