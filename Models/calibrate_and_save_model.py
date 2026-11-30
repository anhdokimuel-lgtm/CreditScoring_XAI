import sys
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Models.feature_selection_woe_iv import load_historical_data
from Models.model_classes import CalibratedCreditModel
from Models.train_and_compare_models import build_preprocessor, split_train_val_test
from Utils.FileUtil import FileUtil


def ks_statistic(y_true: pd.Series, y_prob: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def find_cost_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray, fn_cost: float = 5.0, fp_cost: float = 1.0) -> float:
    best_t = 0.20
    best_cost = float("inf")
    for t in np.arange(0.05, 0.80, 0.01):
        y_pred = (y_prob >= t).astype(int)
        _, fp, fn, _ = confusion_matrix(y_true, y_pred).ravel()
        cost = fn * fn_cost + fp * fp_cost
        if cost < best_cost:
            best_cost = cost
            best_t = float(t)
    return round(best_t, 2)


def calibrate_and_evaluate(password: str, model_output_path: Path) -> None:
    df = load_historical_data(password)
    X = df.drop(columns=["loan_status"])
    y = df["loan_status"].astype(int)

    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(X, y)

    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    clf = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1
    )
    base_pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
    base_pipe.fit(X_train, y_train)

    val_raw_prob = base_pipe.predict_proba(X_val)[:, 1]
    test_raw_prob = base_pipe.predict_proba(X_test)[:, 1]
    y_val_arr = y_val.to_numpy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_iso = np.zeros(len(y_val_arr))
    oof_platt = np.zeros(len(y_val_arr))

    for tr_idx, va_idx in skf.split(val_raw_prob, y_val_arr):
        iso_fold = IsotonicRegression(out_of_bounds="clip")
        iso_fold.fit(val_raw_prob[tr_idx], y_val_arr[tr_idx])
        oof_iso[va_idx] = np.clip(iso_fold.predict(val_raw_prob[va_idx]), 0.001, 0.999)

        platt_fold = LogisticRegression()
        platt_fold.fit(val_raw_prob[tr_idx].reshape(-1, 1), y_val_arr[tr_idx])
        oof_platt[va_idx] = np.clip(platt_fold.predict_proba(val_raw_prob[va_idx].reshape(-1, 1))[:, 1], 0.001, 0.999)

    brier_raw_val = brier_score_loss(y_val_arr, val_raw_prob)
    brier_iso_cv = brier_score_loss(y_val_arr, oof_iso)
    brier_platt_cv = brier_score_loss(y_val_arr, oof_platt)

    if brier_iso_cv <= brier_platt_cv:
        best_method = "isotonic"
        best_calibrator = IsotonicRegression(out_of_bounds="clip").fit(val_raw_prob, y_val_arr)
        opt_threshold = find_cost_optimal_threshold(y_val_arr, oof_iso, fn_cost=5.0, fp_cost=1.0)
    else:
        best_method = "platt"
        best_calibrator = LogisticRegression().fit(val_raw_prob.reshape(-1, 1), y_val_arr)
        opt_threshold = find_cost_optimal_threshold(y_val_arr, oof_platt, fn_cost=5.0, fp_cost=1.0)

    final_model = CalibratedCreditModel(
        base_pipeline=base_pipe,
        calibrator=best_calibrator,
        method=best_method,
        feature_names=X_train.columns.tolist(),
        optimal_threshold=opt_threshold,
    )

    test_cal_prob = final_model.predict_proba(X_test)
    auc_raw = roc_auc_score(y_test, test_raw_prob)
    auc_cal = roc_auc_score(y_test, test_cal_prob)

    print("=== SO SANH CALIBRATION BANG 5-FOLD CV TREN VALIDATION SET ===")
    print(f"Brier Score (Truoc Calibration):   {brier_raw_val:.4f}")
    print(f"Brier Score (Platt 5-Fold CV):     {brier_platt_cv:.4f}")
    print(f"Brier Score (Isotonic 5-Fold CV):  {brier_iso_cv:.4f}")
    print(f"=> Chon phuong phap: {best_method.upper()} | Nguong cat toi uu (FN=5, FP=1): {opt_threshold}")

    print("\n=== DANH GIA CUOI CUNG TREN TEST SET (4,862 BAN GHI) ===")
    summary = pd.DataFrame([
        {
            "Stage": "Raw_LightGBM_CostSensitive",
            "ROC_AUC": round(auc_raw, 4),
            "Gini": round(2 * auc_raw - 1, 4),
            "PR_AUC": round(average_precision_score(y_test, test_raw_prob), 4),
            "KS": round(ks_statistic(y_test, test_raw_prob), 4),
            "Brier_Score": round(brier_score_loss(y_test, test_raw_prob), 4),
            "Log_Loss": round(log_loss(y_test, test_raw_prob), 4),
            "Mean_PD": round(float(np.mean(test_raw_prob)), 4),
        },
        {
            "Stage": f"Calibrated_{best_method}",
            "ROC_AUC": round(auc_cal, 4),
            "Gini": round(2 * auc_cal - 1, 4),
            "PR_AUC": round(average_precision_score(y_test, test_cal_prob), 4),
            "KS": round(ks_statistic(y_test, test_cal_prob), 4),
            "Brier_Score": round(brier_score_loss(y_test, test_cal_prob), 4),
            "Log_Loss": round(log_loss(y_test, test_cal_prob), 4),
            "Mean_PD": round(float(np.mean(test_cal_prob)), 4),
        },
    ])
    print(summary.to_string(index=False))

    if FileUtil.save_model(final_model, model_output_path):
        print(f"\nDa luu model chinh thuc tai: {model_output_path}")


if __name__ == "__main__":
    output_file = PROJECT_ROOT / "Models" / "credit_scoring_calibrated.pkl"
    calibrate_and_evaluate(password="@Obama123", model_output_path=output_file)