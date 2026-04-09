"""
ML Model 4: Association Rules (Winning Conditions - Apriori)
ML Model 5: Upset Detection (Logistic Regression)
"""

import json
import os
import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

sys.path.append(os.path.dirname(__file__))
from features import build_match_features, load_matches_and_deliveries, normalize_gender_value  # noqa: E402

load_dotenv()

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
MODELS_DIR = os.path.join(_ROOT, "models")
RESULTS_DIR = os.path.join(_ROOT, "results")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def _resolve_scope(gender: str | None) -> tuple[str, str]:
    scope = normalize_gender_value(gender, default="all")
    suffix = f"_{scope}" if scope in {"male", "female"} else ""
    return scope, suffix


def _optimize_binary_threshold(y_true: pd.Series, y_proba: np.ndarray) -> tuple[float, dict[str, float]]:
    """Find threshold that maximizes upset-detection F1 while preserving recall."""
    if len(y_true) == 0:
        return 0.5, {"f1": 0.0, "precision": 0.0, "recall": 0.0}

    best_threshold = 0.5
    best_obj = -1.0
    best_meta = {"f1": 0.0, "precision": 0.0, "recall": 0.0}

    for threshold in np.arange(0.25, 0.61, 0.01):
        y_pred = (y_proba >= threshold).astype(int)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        objective = (0.75 * f1) + (0.25 * recall)
        if objective > best_obj:
            best_obj = objective
            best_threshold = float(threshold)
            best_meta = {
                "f1": round(float(f1), 4),
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
            }

    return round(best_threshold, 3), best_meta


def _upset_eval_metrics(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray) -> dict[str, Any]:
    """Compute robust evaluation matrix for upset detector."""
    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred) * 100), 2),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0) * 100), 2),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0) * 100), 2),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0) * 100), 2),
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

    return metrics


def _correlation_report(df: pd.DataFrame, feature_cols: list[str], target_col: str) -> dict[str, Any]:
    if df.empty:
        return {"targetCorrelations": [], "topFeaturePairs": []}

    corr_input = df[feature_cols + [target_col]].copy()
    corr = corr_input.corr(numeric_only=True).fillna(0.0)

    target_corr = (
        corr[target_col]
        .drop(labels=[target_col], errors="ignore")
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    target_rows = [
        {"feature": str(feature), "correlation": round(float(value), 4)}
        for feature, value in target_corr.items()
    ]

    feat_corr = corr[feature_cols].copy()
    abs_pairs = feat_corr.abs()
    mask = np.triu(np.ones(abs_pairs.shape), k=1).astype(bool)
    pair_series = abs_pairs.where(mask).stack().sort_values(ascending=False).head(8)

    top_pairs = []
    for (a, b), value in pair_series.items():
        top_pairs.append(
            {
                "featureA": str(a),
                "featureB": str(b),
                "absCorrelation": round(float(value), 4),
                "correlation": round(float(feat_corr.loc[a, b]), 4),
            }
        )

    return {"targetCorrelations": target_rows, "topFeaturePairs": top_pairs}


# -- MODEL 4: ASSOCIATION RULES ---------------------------------------
def train_association_rules(gender: str | None = None):
    scope, suffix = _resolve_scope(gender)
    print("\n" + "=" * 55)
    print(f"🔗 MODEL 4: Association Rules (Winning Conditions) [{scope.upper()}]")
    print("=" * 55)

    matches, _ = load_matches_and_deliveries(
        gender=scope if scope != "all" else None,
        strict_gender=scope in {"male", "female"},
    )
    if matches.empty:
        raise ValueError(f"No matches available for association rules in scope '{scope}'")

    transactions = []
    for _, m in matches.iterrows():
        items = []
        toss_won = m.get("toss_winner") == m.get("winner")
        items.append("toss_won" if toss_won else "toss_lost")
        items.append("chose_bat" if m.get("toss_decision") == "bat" else "chose_bowl")

        phase = m.get("tournament_phase", "Group Stage")
        items.append("knockout_match" if phase in ["Semi Final", "Final"] else "group_match")

        items.append("day_night" if m.get("is_day_night", False) else "day_match")

        won = m.get("winner") == m.get("team1")
        items.append("team1_won" if won else "team2_won")
        transactions.append(items)

    if not transactions:
        raise ValueError(f"No transactions generated for association rules in scope '{scope}'")

    te = TransactionEncoder()
    te_array = te.fit_transform(transactions)
    df_enc = pd.DataFrame(te_array, columns=te.columns_)

    freq_items = apriori(df_enc, min_support=0.2, use_colnames=True)
    if freq_items.empty:
        rules = pd.DataFrame(
            columns=["antecedents", "consequents", "support", "confidence", "lift"]
        )
    else:
        rules = association_rules(freq_items, metric="confidence", min_threshold=0.5)
        rules = rules.sort_values("lift", ascending=False)

    win_rules = (
        rules[rules["consequents"].astype(str).str.contains("won")].head(10)
        if not rules.empty
        else pd.DataFrame()
    )

    print(f"\n  📊 Total Rules Found: {len(rules)}")
    print(f"  🏆 Top Winning Condition Rules:")
    for _, r in win_rules.head(5).iterrows():
        ant = ", ".join(list(r["antecedents"]))
        con = ", ".join(list(r["consequents"]))
        print(f"     {ant} → {con} (conf={r['confidence']:.2f}, lift={r['lift']:.2f})")

    model_filename = f"association_rules{suffix}.pkl"
    result_filename = f"association_rules{suffix}.csv"

    with open(os.path.join(MODELS_DIR, model_filename), "wb") as f:
        pickle.dump({"rules": rules, "te": te}, f)

    rules.to_csv(os.path.join(RESULTS_DIR, result_filename), index=False)
    print(f"  ✅ Saved → models/{model_filename}")
    print(f"  ✅ Saved → results/{result_filename}")


# -- MODEL 5: UPSET DETECTION -----------------------------------------
def train_upset_model(gender: str | None = None):
    scope, suffix = _resolve_scope(gender)
    print("\n" + "=" * 55)
    print(f"⚠️  MODEL 5: Upset Detection (Logistic Regression) [{scope.upper()}]")
    print("=" * 55)

    df = build_match_features(gender=scope if scope != "all" else None, strict_gender=scope in {"male", "female"})
    if df.empty:
        raise ValueError(f"No feature rows available for upset model in scope '{scope}'")

    df["is_upset"] = ((df["win_rate_diff"] > 0.05) & (df["target"] == 0)).astype(int)

    print(
        f"  Upsets in dataset: {df['is_upset'].sum()} / {len(df)} matches "
        f"({df['is_upset'].mean()*100:.1f}%)"
    )

    FEATURES = [
        "win_rate_diff", "run_rate_diff", "toss_team1",
        "toss_bat_first", "pp_run_rate_diff",
        "death_wkt_rate_diff", "is_knockout",
    ]
    X = df[FEATURES].fillna(0)
    y = df["is_upset"]

    if y.nunique() < 2:
        raise ValueError(f"Not enough class diversity to train upset model for scope '{scope}'")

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

    base_model = LogisticRegression(max_iter=2000, random_state=42)
    param_grid = [
        {
            "solver": ["liblinear"],
            "penalty": ["l1", "l2"],
            "C": [0.05, 0.1, 0.3, 1.0, 3.0, 10.0],
            "class_weight": ["balanced", None],
        },
        {
            "solver": ["lbfgs"],
            "penalty": ["l2"],
            "C": [0.05, 0.1, 0.3, 1.0, 3.0, 10.0],
            "class_weight": ["balanced", None],
        },
    ]

    min_class_count = int(y_train.value_counts().min())
    cv_folds = min(5, min_class_count)
    if cv_folds < 2:
        raise ValueError(f"Insufficient class diversity to tune upset model for scope '{scope}'")

    tuner = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        scoring="f1",
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42),
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    tuner.fit(X_train, y_train)

    best_params = tuner.best_params_
    model = LogisticRegression(max_iter=2000, random_state=42, **best_params)
    model.fit(X_train_val, y_train_val)

    val_proba = model.predict_proba(X_val)[:, 1]
    decision_threshold, threshold_metrics = _optimize_binary_threshold(y_val, val_proba)

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= decision_threshold).astype(int)

    eval_metrics = _upset_eval_metrics(y_test, y_pred, y_proba)
    corr_report = _correlation_report(df, FEATURES, "is_upset")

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
    print(f"     Best Threshold   : {decision_threshold}")
    print(f"\n{classification_report(y_test, y_pred, zero_division=0)}")

    model_filename = f"upset_detector_lr{suffix}.pkl"
    with open(os.path.join(MODELS_DIR, model_filename), "wb") as f:
        pickle.dump(
            {
                "model": model,
                "features": FEATURES,
                "decision_threshold": decision_threshold,
                "threshold_validation": threshold_metrics,
                "best_params": best_params,
            },
            f,
        )

    metrics_path = os.path.join(RESULTS_DIR, "metrics.json")
    try:
        with open(metrics_path) as f:
            m = json.load(f)
    except Exception:
        m = {}
    metric_key = "upset_detection" if scope == "all" else f"upset_detection_{scope}"
    m[metric_key] = {
        "accuracy": eval_metrics["accuracy"],
        "precision": eval_metrics["precision"],
        "recall": eval_metrics["recall"],
        "f1": eval_metrics["f1"],
        "balanced_accuracy": eval_metrics["balanced_accuracy"],
        "roc_auc": eval_metrics["roc_auc"],
        "pr_auc": eval_metrics["pr_auc"],
        "decision_threshold": decision_threshold,
        "confusion_matrix": eval_metrics["confusion_matrix"],
        "best_params": {key: (float(value) if isinstance(value, np.floating) else int(value) if isinstance(value, np.integer) else value) for key, value in best_params.items()},
        "correlation": corr_report,
        "scope": scope,
    }
    with open(metrics_path, "w") as f:
        json.dump(m, f, indent=2)

    print(f"  ✅ Saved → models/{model_filename}")


if __name__ == "__main__":
    for model_scope in ["male", "female", None]:
        train_association_rules(model_scope)
        train_upset_model(model_scope)
