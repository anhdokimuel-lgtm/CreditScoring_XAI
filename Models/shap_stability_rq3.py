import sys
import warnings
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from scipy.stats import spearmanr

warnings.filterwarnings("ignore", message=".*LightGBM binary classifier with TreeExplainer.*")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Models.feature_selection_woe_iv import load_historical_data
from Models.train_and_compare_models import build_preprocessor, split_train_val_test

CHARTS_DIR = PROJECT_ROOT / "Charts"


def evaluate_shap_stability_and_beeswarm(password: str, sample_size: int = 1000) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_historical_data(password)
    X = df.drop(columns=["loan_status"])
    y = df["loan_status"].astype(int)
    X_train, _, X_test, y_train, _, _ = split_train_val_test(X, y)

    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    prep = build_preprocessor(num_cols, cat_cols)

    X_tr_proc = prep.fit_transform(X_train)
    X_te_proc = prep.transform(X_test.iloc[:sample_size])
    feature_names = prep.get_feature_names_out().tolist()

    clf_cs = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1
    )
    clf_cs.fit(X_tr_proc, y_train)

    X_tr_sm, y_tr_sm = SMOTE(random_state=42).fit_resample(X_tr_proc, y_train)
    clf_sm = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, random_state=42, n_jobs=-1, verbose=-1
    )
    clf_sm.fit(X_tr_sm, y_tr_sm)

    sv_cs_raw = shap.TreeExplainer(clf_cs).shap_values(X_te_proc)
    sv_sm_raw = shap.TreeExplainer(clf_sm).shap_values(X_te_proc)

    sv_cs = sv_cs_raw[1] if isinstance(sv_cs_raw, list) else (sv_cs_raw[:, :, 1] if sv_cs_raw.ndim == 3 else sv_cs_raw)
    sv_sm = sv_sm_raw[1] if isinstance(sv_sm_raw, list) else (sv_sm_raw[:, :, 1] if sv_sm_raw.ndim == 3 else sv_sm_raw)

    mean_abs_cs = np.mean(np.abs(sv_cs), axis=0)
    mean_abs_sm = np.mean(np.abs(sv_sm), axis=0)
    global_rho, global_p = spearmanr(mean_abs_cs, mean_abs_sm)

    row_rhos = []
    top5_jaccards = []
    for i in range(len(X_te_proc)):
        rho, _ = spearmanr(sv_cs[i], sv_sm[i])
        if not np.isnan(rho):
            row_rhos.append(rho)
        top5_cs = set(np.argsort(np.abs(sv_cs[i]))[-5:])
        top5_sm = set(np.argsort(np.abs(sv_sm[i]))[-5:])
        top5_jaccards.append(len(top5_cs & top5_sm) / len(top5_cs | top5_sm))

    print("=== DO ON DINH GIA TRI SHAP: COST-SENSITIVE VS SMOTE (RQ3) ===")
    print(f"Global Feature Ranking Spearman rho: {global_rho:.4f} (p-value = {global_p:.2e})")
    print(f"Local SHAP Mean Spearman rho (1,000 ho so Test): {np.mean(row_rhos):.4f}")
    print(f"Top-5 Feature Jaccard Overlap trung binh:       {np.mean(top5_jaccards) * 100:.2f}%")

    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]
    plt.figure(figsize=(9, 5.5), dpi=300)
    shap.summary_plot(sv_cs, X_te_proc, feature_names=clean_names, max_display=12, show=False)
    plt.title("Global SHAP Summary (Beeswarm Plot) - LightGBM Cost-Sensitive", fontweight="bold")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "fig7_shap_beeswarm.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Da luu Global SHAP Beeswarm Plot tai: {CHARTS_DIR / 'fig7_shap_beeswarm.png'}")


if __name__ == "__main__":
    evaluate_shap_stability_and_beeswarm(password="@Obama123")