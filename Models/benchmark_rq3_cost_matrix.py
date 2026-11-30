import sys
from pathlib import Path
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Models.feature_selection_woe_iv import calculate_iv_for_feature, interpret_iv, load_historical_data
from Models.train_and_compare_models import build_preprocessor, split_train_val_test


def ks_statistic(y_true: pd.Series, y_prob: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def fit_transform_woe(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame):
    X_train_woe = pd.DataFrame(index=X_train.index)
    X_val_woe = pd.DataFrame(index=X_val.index)

    for col in X_train.columns:
        is_num = pd.api.types.is_numeric_dtype(X_train[col])
        if is_num:
            non_null = X_train[col].dropna()
            _, bin_edges = pd.qcut(non_null, q=10, duplicates="drop", retbins=True)
            bin_edges[0] = -np.inf
            bin_edges[-1] = np.inf
            tr_grp = pd.cut(X_train[col], bins=bin_edges).astype(str).fillna("MISSING")
            va_grp = pd.cut(X_val[col], bins=bin_edges).astype(str).fillna("MISSING")
        else:
            tr_grp = X_train[col].fillna("MISSING").astype(str)
            va_grp = X_val[col].fillna("MISSING").astype(str)

        stats = pd.DataFrame({"grp": tr_grp, "y": y_train}).groupby("grp")["y"].agg(["count", "sum"])
        stats["good"] = stats["count"] - stats["sum"]
        total_bad = stats["sum"].sum()
        total_good = stats["good"].sum()
        dist_bad = (stats["sum"] + 0.5) / (total_bad + 0.5 * len(stats))
        dist_good = (stats["good"] + 0.5) / (total_good + 0.5 * len(stats))
        woe_map = np.log(dist_good / dist_bad).to_dict()

        X_train_woe[col] = tr_grp.map(woe_map).fillna(0.0)
        X_val_woe[col] = va_grp.map(woe_map).fillna(0.0)

    return X_train_woe, X_val_woe


def find_cost_optimal_threshold(y_true: pd.Series, y_prob: np.ndarray, fn_cost: float = 5.0, fp_cost: float = 1.0):
    best_t = 0.5
    best_cost = float("inf")
    for t in np.arange(0.05, 0.96, 0.01):
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        total_cost = fn * fn_cost + fp * fp_cost
        if total_cost < best_cost:
            best_cost = total_cost
            best_t = float(t)
    return round(best_t, 2), float(best_cost)


def run_full_benchmark(password: str) -> None:
    df = load_historical_data(password)
    X = df.drop(columns=["loan_status"])
    y = df["loan_status"].astype(int)

    X_train, X_val, X_test, y_train, y_val, _ = split_train_val_test(X, y)
    print(f"Split 70/15/15 -> Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}\n")

    iv_rows = []
    for col in X_train.columns:
        is_num = pd.api.types.is_numeric_dtype(X_train[col])
        iv_val = calculate_iv_for_feature(X_train[col], y_train, is_numeric=is_num)
        iv_rows.append({"feature": col, "IV_70pct_Train": round(iv_val, 4), "power": interpret_iv(iv_val)})
    print("=== 1. BANG IV TREN TRAIN SET 70% ===")
    print(pd.DataFrame(iv_rows).sort_values(by="IV_70pct_Train", ascending=False).to_string(index=False))

    X_tr_woe, X_va_woe = fit_transform_woe(X_train, y_train, X_val)
    woe_lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    woe_lr.fit(X_tr_woe, y_train)
    woe_prob = woe_lr.predict_proba(X_va_woe)[:, 1]
    woe_val_pred = woe_lr.predict(X_va_woe)

    woe_auc = roc_auc_score(y_val, woe_prob)
    all_results = [{
        "Strategy": "CostSensitive",
        "Model": "Logistic_WOE_Baseline",
        "ROC_AUC": round(woe_auc, 4),
        "Gini": round(2 * woe_auc - 1, 4),
        "PR_AUC": round(average_precision_score(y_val, woe_prob), 4),
        "KS": round(ks_statistic(y_val, woe_prob), 4),
        "Recall_1": round(recall_score(y_val, woe_val_pred), 4),
        "F1_1": round(f1_score(y_val, woe_val_pred), 4),
        "Brier": round(brier_score_loss(y_val, woe_prob), 4),
    }]

    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    preprocessor = build_preprocessor(num_cols, cat_cols)

    X_tr_proc = preprocessor.fit_transform(X_train)
    X_va_proc = preprocessor.transform(X_val)

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    spw = n_neg / n_pos

    smote = SMOTE(random_state=42)
    X_tr_smote, y_tr_smote = smote.fit_resample(X_tr_proc, y_train)

    cost_models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=42),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, scale_pos_weight=spw, eval_metric="logloss", random_state=42, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1),
    }

    smote_models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, eval_metric="logloss", random_state=42, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=42, n_jobs=-1, verbose=-1),
    }

    best_prob = None
    best_model_label = ""
    best_auc = -1.0

    for strategy, model_dict, X_fit, y_fit in [
        ("CostSensitive", cost_models, X_tr_proc, y_train),
        ("SMOTE", smote_models, X_tr_smote, y_tr_smote),
    ]:
        for name, clf in model_dict.items():
            clf.fit(X_fit, y_fit)
            y_prob = clf.predict_proba(X_va_proc)[:, 1]
            y_pred = clf.predict(X_va_proc)
            auc = roc_auc_score(y_val, y_prob)

            if auc > best_auc:
                best_auc = auc
                best_prob = y_prob
                best_model_label = f"{strategy} - {name}"

            all_results.append({
                "Strategy": strategy,
                "Model": name,
                "ROC_AUC": round(auc, 4),
                "Gini": round(2 * auc - 1, 4),
                "PR_AUC": round(average_precision_score(y_val, y_prob), 4),
                "KS": round(ks_statistic(y_val, y_prob), 4),
                "Recall_1": round(recall_score(y_val, y_pred), 4),
                "F1_1": round(f1_score(y_val, y_pred), 4),
                "Brier": round(brier_score_loss(y_val, y_prob), 4),
            })

    res_df = pd.DataFrame(all_results).sort_values(by="ROC_AUC", ascending=False).reset_index(drop=True)
    print("\n=== 2. SO SANH MO HINH: COST-SENSITIVE VS SMOTE (VALIDATION SET) ===")
    print(res_df.to_string(index=False))

    opt_t, min_cost = find_cost_optimal_threshold(y_val, best_prob, fn_cost=5.0, fp_cost=1.0)
    print(f"\n=== 3. NGUONG CAT TOI UU THEO MA TRAN CHI PHI (FN=5, FP=1) ===")
    print(f"Mo hinh tot nhat: {best_model_label} (ROC_AUC={best_auc:.4f})")
    print(f"Nguong cat toi uu (Optimal Threshold): {opt_t} | Tong chi phi nho nhat: {min_cost}")


if __name__ == "__main__":
    run_full_benchmark(password="@Obama123")