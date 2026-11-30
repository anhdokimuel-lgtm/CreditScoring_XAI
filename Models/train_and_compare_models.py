import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Models.feature_selection_woe_iv import load_historical_data


def split_train_val_test(X: pd.DataFrame, y: pd.Series, random_state: int = 42):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=random_state, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=random_state, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def ks_statistic(y_true: pd.Series, y_prob: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )


def get_candidate_models(scale_pos_weight: float) -> dict:
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=42
        ),
    }

    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
    except ImportError:
        pass

    try:
        from lightgbm import LGBMClassifier

        models["LightGBM"] = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
    except ImportError:
        pass

    return models


def run_benchmark(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    scenario_name: str,
) -> pd.DataFrame:
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / n_pos

    models = get_candidate_models(scale_pos_weight)
    results = []

    for name, clf in models.items():
        preprocessor = build_preprocessor(numeric_cols, categorical_cols)
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
        pipe.fit(X_train, y_train)

        y_prob = pipe.predict_proba(X_val)[:, 1]
        y_pred = pipe.predict(X_val)

        results.append({
            "Scenario": scenario_name,
            "Model": name,
            "ROC_AUC": round(roc_auc_score(y_val, y_prob), 4),
            "PR_AUC": round(average_precision_score(y_val, y_prob), 4),
            "KS": round(ks_statistic(y_val, y_prob), 4),
            "Recall_Default": round(recall_score(y_val, y_pred), 4),
            "F1_Default": round(f1_score(y_val, y_pred), 4),
            "Brier_Score": round(brier_score_loss(y_val, y_prob), 4),
        })

    return pd.DataFrame(results).sort_values(by="ROC_AUC", ascending=False).reset_index(drop=True)


def evaluate_all_scenarios(password: str) -> None:
    df = load_historical_data(password)
    X = df.drop(columns=["loan_status"])
    y = df["loan_status"].astype(int)

    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(X, y)
    print(f"Split 70/15/15 -> Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}\n")

    res_full = run_benchmark(X_train, X_val, y_train, y_val, "Full_11_Features")
    drop_cols = ["loan_grade", "loan_int_rate"]
    res_no_leak = run_benchmark(
        X_train.drop(columns=drop_cols),
        X_val.drop(columns=drop_cols),
        y_train,
        y_val,
        "No_Grade_Rate_9_Features",
    )

    print("=== KICH BAN A: FULL 11 BIEN (VALIDATION SET) ===")
    print(res_full.to_string(index=False))
    print("\n=== KICH BAN B: BO loan_grade & loan_int_rate (VALIDATION SET) ===")
    print(res_no_leak.to_string(index=False))


if __name__ == "__main__":
    evaluate_all_scenarios(password="@Obama123")