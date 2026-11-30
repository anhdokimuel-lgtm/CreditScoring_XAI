from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHARTS_DIR = PROJECT_ROOT / "Charts"


def draw_layer_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    header_h: float,
    title: str,
    lines: list[str],
    header_bg: str = "#EAECEF",
    border_lw: float = 1.5,
) -> None:
    body = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor="#FFFFFF",
        edgecolor="#111111",
        linewidth=border_lw,
        zorder=2,
    )
    ax.add_patch(body)

    header = FancyBboxPatch(
        (x, y + h - header_h),
        w,
        header_h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=header_bg,
        edgecolor="#111111",
        linewidth=border_lw,
        zorder=3,
    )
    ax.add_patch(header)

    ax.text(
        x + w / 2,
        y + h - header_h / 2,
        title,
        ha="center",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color="#111111",
        zorder=4,
    )

    content_top = y + h - header_h - 0.20
    line_step = (h - header_h - 0.34) / max(len(lines), 1)
    for idx, text in enumerate(lines):
        ax.text(
            x + 0.25,
            content_top - idx * line_step,
            text,
            ha="left",
            va="top",
            fontsize=9.1,
            color="#111111",
            zorder=4,
        )


def draw_arrow(ax, x_center: float, y_top: float, y_bottom: float) -> None:
    arrow = FancyArrowPatch(
        (x_center, y_top),
        (x_center, y_bottom),
        arrowstyle="-|>,head_length=8,head_width=5",
        color="#111111",
        linewidth=1.6,
        zorder=5,
    )
    ax.add_patch(arrow)


def generate_ga_diagram() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"

    fig, ax = plt.subplots(figsize=(11.5, 13.5), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 14.8)
    ax.axis("off")

    ax.text(
        6.0,
        14.42,
        "KIẾN TRÚC TỔNG THỂ HỆ THỐNG CHẤM ĐIỂM TÍN DỤNG & XAI (GENERAL ARCHITECTURE)",
        ha="center",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color="#111111",
    )

    draw_layer_box(
        ax,
        x=0.5,
        y=11.9,
        w=11.0,
        h=2.1,
        header_h=0.45,
        title="TẦNG 1: THU THẬP, KIỂM SOÁT CHẤT LƯỢNG (GIGO) & CƠ SỞ DỮ LIỆU MYSQL",
        lines=[
            "- Nguồn dữ liệu: Credit Risk Dataset (Data/credit_risk_dataset.csv — 32,581 hồ sơ gốc, 12 thuộc tính).",
            "- Lọc GIGO (prepare_credit_dataset.py): Loại 165 trùng lặp, 6 tuổi ngoài [18, 90], 2 thâm niên > tuổi - 14.",
            "- Đầu ra sạch: 32,408 hồ sơ (giữ NULL ở person_emp_length [887] & loan_int_rate [3,093] chống Data Leakage).",
            "- Lưu trữ 3NF trên MySQL (credit_scoring_db): applicants, loan_applications, scoring_results.",
        ],
    )

    draw_arrow(ax, 6.0, 11.86, 11.34)

    draw_layer_box(
        ax,
        x=0.5,
        y=9.45,
        w=11.0,
        h=1.85,
        header_h=0.45,
        title="TẦNG 2: PHÂN TÍCH MÔ TẢ (EDA) & SÀNG LỌC ĐẶC TRƯNG NGÂN HÀNG",
        lines=[
            "- Thống kê phân phối (eda_analysis.py): Mean, Median, Std, Skewness, Kurtosis & kiểm định ngoại lai IQR Boxplot (fig8).",
            "- Phân tích đa chiều: Bảng chéo Pivot Table 2 chiều (loan_grade x person_home_ownership) & tỷ lệ vỡ nợ (fig1).",
            "- Định lượng tín dụng (feature_selection_woe_iv.py): Tính WOE & Information Value (IV) trên 70% Train Set (fig2).",
        ],
    )

    draw_arrow(ax, 6.0, 9.41, 8.89)

    tier3_outer = FancyBboxPatch(
        (0.5, 3.65),
        11.0,
        5.2,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor="#FFFFFF",
        edgecolor="#111111",
        linewidth=1.5,
        zorder=2,
    )
    ax.add_patch(tier3_outer)

    tier3_header = FancyBboxPatch(
        (0.5, 8.40),
        11.0,
        0.45,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#EAECEF",
        edgecolor="#111111",
        linewidth=1.5,
        zorder=3,
    )
    ax.add_patch(tier3_header)
    ax.text(
        6.0,
        8.625,
        "TẦNG 3: PIPELINE HỌC MÁY CHỐNG RÒ RỈ DỮ LIỆU (STRATIFIED 70/15/15) & XAI",
        ha="center",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color="#111111",
        zorder=4,
    )

    ax.text(
        6.0,
        8.12,
        "Chia 70% Train (22,685) / 15% Val (4,861) / 15% Test (4,862) — Chỉ Fit Imputer, Scaler, OneHotEncoder trên TRAIN",
        ha="center",
        va="center",
        fontsize=9.1,
        fontweight="bold",
        color="#111111",
        zorder=4,
    )

    draw_layer_box(
        ax,
        x=0.75,
        y=4.45,
        w=3.35,
        h=3.4,
        header_h=0.40,
        title="Nhánh 1: Phân loại & Calibration",
        lines=[
            "- 11 cấu hình: Logistic (OneHot,",
            "  WOE Baseline), RF, HistGB,",
            "  XGBoost, LightGBM.",
            "- Đối chứng Cost-Sensitive vs.",
            "  SMOTE chỉ trên Train (fig3).",
            "- 5-Fold CV Calibration (Val):",
            "  Isotonic vs. Platt (fig4).",
            "- Ngưỡng chi phí (FN=5, FP=1):",
            "  t_reject=0.17 | t_review=0.10.",
        ],
        header_bg="#F5F6F8",
        border_lw=1.1,
    )

    draw_layer_box(
        ax,
        x=4.32,
        y=4.45,
        w=3.35,
        h=3.4,
        header_h=0.40,
        title="Nhánh 2: Gom cụm K-Means",
        lines=[
            "- Huấn luyện độc lập hoàn toàn",
            "  với nhãn loan_status & PD.",
            "- Đầu vào: 7 biến số tài chính",
            "  chuẩn hóa StandardScaler.",
            "- Chọn k=3 tối ưu bằng đạo hàm",
            "  bậc 2 cực đại (10,483.0) (fig5).",
            "- 3 phân khúc & trực quan hóa",
            "  3D Plotly (fig9_kmeans_3d).",
        ],
        header_bg="#F5F6F8",
        border_lw=1.1,
    )

    draw_layer_box(
        ax,
        x=7.90,
        y=4.45,
        w=3.35,
        h=3.4,
        header_h=0.40,
        title="Nhánh 3: Giải thích TreeSHAP",
        lines=[
            "- Global Mean |SHAP| (fig6) &",
            "  Beeswarm Plot (fig7).",
            "- Kiểm định ổn định SHAP (RQ3):",
            "  Cost-Sensitive vs. SMOTE",
            "  (Spearman rho & Top-5 Jaccard).",
            "- Local SHAP gộp One-Hot về",
            "  11 biến gốc & Scorecard",
            "  [300, 850] + Adverse Action.",
        ],
        header_bg="#F5F6F8",
        border_lw=1.1,
    )

    ax.text(
        6.0,
        4.02,
        "Đóng gói mô hình qua Utils/FileUtil.py: credit_scoring_calibrated.pkl & kmeans_segmentation.pkl",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#111111",
        zorder=4,
    )

    draw_arrow(ax, 6.0, 3.61, 3.09)

    draw_layer_box(
        ax,
        x=0.5,
        y=0.45,
        w=11.0,
        h=2.6,
        header_h=0.45,
        title="TẦNG 4: PHẦN MỀM TƯƠNG TÁC PYQT6 (App/MainWindow.ui -> App/MainWindowEx.py)",
        lines=[
            "- Tầng kết nối: Connector.py (ACID Transaction: start_transaction / commit / rollback) & FileUtil.py nạp 2 file .pkl.",
            "- Tab 1 — Thẩm định & XAI: Nhập 10 thông số (tự động tính DTI), hiển thị Quyết định 3 vùng, Credit Score, biểu đồ",
            "  SHAP + NavigationToolbar2QT, văn bản Adverse Action Notice (RQ4) và lưu vào MySQL.",
            "- Tab 2 — Quản lý Hồ sơ: Tìm kiếm, lọc, xóa (CRUD), phân trang SQL (LIMIT 20 OFFSET), Import CSV & Export Excel/JSON/XML.",
            "- Tab 3 — Dashboard EDA & K-Means: Trực quan hóa tỷ lệ vỡ nợ theo Loan Grade và 3 phân khúc K-Means từ MySQL.",
        ],
    )

    out_path = CHARTS_DIR / "fig0_general_architecture.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Da xuat so do GA trang den tai: {out_path}")


if __name__ == "__main__":
    generate_ga_diagram()