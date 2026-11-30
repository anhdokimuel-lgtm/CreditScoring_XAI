import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Models.feature_selection_woe_iv import load_historical_data
from Models.model_classes import CustomerSegmenter
from Utils.FileUtil import FileUtil

CHARTS_DIR = PROJECT_ROOT / "Charts"


def run_eda_and_3d_kmeans(password: str) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_historical_data(password)

    num_cols = [
        "person_age",
        "person_income",
        "person_emp_length",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_cred_hist_length",
    ]

    print("=== 1. THONG KE MO TA, SKEWNESS & KURTOSIS ===")
    desc = df[num_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]]
    desc["skewness"] = df[num_cols].skew()
    desc["kurtosis"] = df[num_cols].kurtosis()
    print(desc.round(2))

    print("\n=== 2. PHAN TICH NGOAI LAI THONG KE THEO IQR ===")
    iqr_rows = []
    for col in num_cols:
        s = df[col].dropna()
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = int(((s < lower) | (s > upper)).sum())
        iqr_rows.append({
            "feature": col,
            "Q1": round(q1, 2),
            "Q3": round(q3, 2),
            "IQR": round(iqr, 2),
            "Upper_Fence": round(upper, 2),
            "Outlier_Count": outliers,
            "Outlier_Pct": round(outliers / len(s) * 100, 2),
        })
    print(pd.DataFrame(iqr_rows).to_string(index=False))

    fig, axes = plt.subplots(1, 4, figsize=(13, 4), dpi=300)
    box_cols = ["person_age", "person_income", "loan_amnt", "loan_percent_income"]
    for ax, col in zip(axes, box_cols):
        ax.boxplot(df[col].dropna(), patch_artist=True, boxprops={"facecolor": "#2e75b6"})
        ax.set_title(col, fontsize=9, fontweight="bold")
    fig.suptitle("IQR Boxplots of Key Financial Variables", fontweight="bold")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "fig8_eda_iqr_boxplot.png", dpi=300)
    plt.close(fig)

    print("\n=== 3. PIVOT TABLE 2 CHIEU: TY LE VO NO (%) THEO LOAN_GRADE x HOME_OWNERSHIP ===")
    pivot = pd.pivot_table(
        df,
        values="loan_status",
        index="loan_grade",
        columns="person_home_ownership",
        aggfunc=lambda s: round(s.mean() * 100, 2),
    )
    print(pivot)

    segmenter = FileUtil.load_model(PROJECT_ROOT / "Models" / "kmeans_segmentation.pkl")
    sample_df = df.sample(n=3000, random_state=42).copy()
    seg_out = segmenter.predict(sample_df)
    sample_df["risk_segment"] = seg_out["risk_segment"].values

    fig_3d = px.scatter_3d(
        sample_df,
        x="person_income",
        y="loan_amnt",
        z="loan_percent_income",
        color="risk_segment",
        title="3D K-Means Customer Segmentation (Sample = 3,000)",
        opacity=0.75,
    )
    fig_3d.write_html(CHARTS_DIR / "fig9_kmeans_3d.html")
    print(f"\nDa luu IQR Boxplot tai: {CHARTS_DIR / 'fig8_eda_iqr_boxplot.png'}")
    print(f"Da luu 3D Plotly K-Means tai: {CHARTS_DIR / 'fig9_kmeans_3d.html'}")


if __name__ == "__main__":
    run_eda_and_3d_kmeans(password="@Obama123")