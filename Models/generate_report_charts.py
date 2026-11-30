import sys
import warnings
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore", message=".*LightGBM binary classifier with TreeExplainer.*")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Models.feature_selection_woe_iv import calculate_iv_for_feature, load_historical_data
from Models.model_classes import CalibratedCreditModel, CustomerSegmenter
from Models.train_and_compare_models import split_train_val_test
from Utils.FileUtil import FileUtil

plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["font.size"] = 10

CHARTS_DIR = PROJECT_ROOT / "Charts"


def generate_all_charts(password: str) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_historical_data(password)
    X = df.drop(columns=["loan_status"])
    y = df["loan_status"].astype(int)
    X_train, _, X_test, y_train, _, y_test = split_train_val_test(X, y)

    scoring_model = FileUtil.load_model(PROJECT_ROOT / "Models" / "credit_scoring_calibrated.pkl")
    segmenter = FileUtil.load_model(PROJECT_ROOT / "Models" / "kmeans_segmentation.pkl")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)
    grade_df = df.groupby("loan_grade")["loan_status"].mean().mul(100).reset_index()
    bars1 = ax1.bar(grade_df["loan_grade"], grade_df["loan_status"], color="#1f4e79")
    ax1.set_title("Default Rate (%) by Loan Grade", fontweight="bold")
    ax1.set_ylabel("Default Rate (%)")
    ax1.set_ylim(0, 110)
    for b in bars1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.1f}%", ha="center", fontsize=8)

    home_df = df.groupby("person_home_ownership")["loan_status"].mean().mul(100).sort_values(ascending=False).reset_index()
    bars2 = ax2.bar(home_df["person_home_ownership"], home_df["loan_status"], color="#2e75b6")
    ax2.set_title("Default Rate (%) by Home Ownership", fontweight="bold")
    ax2.set_ylim(0, 40)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}%", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "fig1_eda_default_rates.png", dpi=300)
    plt.close(fig)

    iv_rows = []
    for col in X_train.columns:
        is_num = pd.api.types.is_numeric_dtype(X_train[col])
        iv_rows.append({"feature": col, "IV": calculate_iv_for_feature(X_train[col], y_train, is_numeric=is_num)})
    iv_df = pd.DataFrame(iv_rows).sort_values("IV", ascending=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    colors_iv = ["#c00000" if v > 0.5 else ("#1f4e79" if v >= 0.1 else "#7f7f7f") for v in iv_df["IV"]]
    bars = ax.barh(iv_df["feature"], iv_df["IV"], color=colors_iv)
    ax.axvline(0.02, color="#7f7f7f", linestyle="--", linewidth=0.9, label="Useless (<0.02)")
    ax.axvline(0.50, color="#c00000", linestyle="--", linewidth=0.9, label="Suspicious (>0.50)")
    ax.set_title("Information Value (IV) Ranking on 70% Train Set", fontweight="bold")
    ax.set_xlabel("Information Value")
    ax.set_xlim(0, 1.02)
    for b in bars:
        ax.text(b.get_width() + 0.015, b.get_y() + b.get_height() / 2, f"{b.get_width():.4f}", va="center", fontsize=8)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "fig2_woe_iv_ranking.png", dpi=300)
    plt.close(fig)

    models_lbl = ["LightGBM", "XGBoost", "HistGB", "RandomForest", "LogisticReg"]
    auc_cs = [0.9480, 0.9465, 0.9452, 0.9359, 0.8774]
    auc_sm = [0.9450, 0.9364, 0.9420, 0.9343, 0.8772]
    x_pos = np.arange(len(models_lbl))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=300)
    b1 = ax.bar(x_pos - width / 2, auc_cs, width, label="Cost-Sensitive", color="#1f4e79")
    b2 = ax.bar(x_pos + width / 2, auc_sm, width, label="SMOTE (Train only)", color="#ed7d31")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(models_lbl)
    ax.set_ylim(0.84, 0.97)
    ax.set_ylabel("ROC-AUC (Validation Set)")
    ax.set_title("Model Performance: Cost-Sensitive vs. SMOTE", fontweight="bold")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002, f"{b.get_height():.4f}", ha="center", fontsize=7.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "fig3_cost_sensitive_vs_smote.png", dpi=300)
    plt.close(fig)

    raw_prob = scoring_model.predict_raw_proba(X_test)
    cal_prob = scoring_model.predict_proba(X_test)
    fpr_c, tpr_c, _ = roc_curve(y_test, cal_prob)
    auc_c = roc_auc_score(y_test, cal_prob)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=300)
    ax1.plot(fpr_c, tpr_c, color="#1f4e79", lw=2, label=f"Calibrated LightGBM (AUC = {auc_c:.4f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=1)
    ax1.set_title("ROC Curve (Test Set)", fontweight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right", fontsize=8.5)

    prob_true_raw, prob_pred_raw = calibration_curve(y_test, raw_prob, n_bins=10)
    prob_true_cal, prob_pred_cal = calibration_curve(y_test, cal_prob, n_bins=10)
    ax2.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly Calibrated")
    ax2.plot(prob_pred_raw, prob_true_raw, "s-", color="#ed7d31", label="Raw Cost-Sensitive")
    ax2.plot(prob_pred_cal, prob_true_cal, "o-", color="#1f4e79", label="Isotonic Calibrated")
    ax2.set_title("Reliability Diagram / Calibration Curve (Test Set)", fontweight="bold")
    ax2.set_xlabel("Mean Predicted Probability")
    ax2.set_ylabel("Fraction of Positives")
    ax2.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "fig4_roc_and_calibration.png", dpi=300)
    plt.close(fig)

    ks = [2, 3, 4, 5, 6]
    inertias = [129700.3, 108995.7, 98774.1, 90153.8, 82859.8]
    seg_pred = segmenter.predict(X_train)
    seg_df = pd.DataFrame({"segment": seg_pred["risk_segment"], "y": y_train.values})
    seg_stats = seg_df.groupby("segment")["y"].mean().mul(100).sort_values(ascending=False).reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), dpi=300)
    ax1.plot(ks, inertias, "o-", color="#1f4e79", lw=2)
    ax1.axvline(3, color="#c00000", linestyle="--", label="Optimal k=3 (Max 2nd Deriv = 10,483)")
    ax1.set_title("K-Means Elbow Curve", fontweight="bold")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia")
    ax1.legend(fontsize=8)

    bars_seg = ax2.bar(seg_stats["segment"], seg_stats["y"], color=["#c00000", "#2e75b6", "#548235"])
    ax2.set_title("Historical Default Rate (%) by K-Means Segment", fontweight="bold")
    ax2.tick_params(axis="x", labelsize=8, rotation=10)
    ax2.set_ylim(0, 48)
    for b in bars_seg:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.2f}%", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "fig5_kmeans_elbow_and_segments.png", dpi=300)
    plt.close(fig)

    sample_test = X_test.iloc[:1000]
    prep = scoring_model.base_pipeline.named_steps["preprocessor"]
    clf = scoring_model.base_pipeline.named_steps["classifier"]
    X_trans = prep.transform(sample_test)
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_trans)
    sv_arr = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)

    trans_names = prep.get_feature_names_out().tolist()
    agg_shap = {col: np.zeros(len(sample_test)) for col in scoring_model.feature_names}
    for j, fname in enumerate(trans_names):
        if fname.startswith("num__"):
            orig = fname.replace("num__", "", 1)
            if orig in agg_shap:
                agg_shap[orig] += sv_arr[:, j]
        elif fname.startswith("cat__"):
            raw_cat = fname.replace("cat__", "", 1)
            for orig in scoring_model.feature_names:
                if raw_cat.startswith(f"{orig}_"):
                    agg_shap[orig] += sv_arr[:, j]
                    break

    mean_abs = pd.Series({k: np.mean(np.abs(v)) for k, v in agg_shap.items()}).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    bars_sh = ax.barh(mean_abs.index, mean_abs.values, color="#1f4e79")
    ax.set_title("Global Feature Importance by Mean |SHAP Value| (Test Sample)", fontweight="bold")
    ax.set_xlabel("Mean |SHAP Value| (Log-Odds Impact)")
    ax.margins(x=0.15)
    for b in bars_sh:
        ax.text(b.get_width() + 0.02, b.get_y() + b.get_height() / 2, f"{b.get_width():.3f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "fig6_shap_global_importance.png", dpi=300)
    plt.close(fig)

    print(f"Da xuat xong 6 bieu do 300 DPI tai: {CHARTS_DIR}")


if __name__ == "__main__":
    generate_all_charts(password="@Obama123")