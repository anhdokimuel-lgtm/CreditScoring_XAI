import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import shap

warnings.filterwarnings("ignore", category=UserWarning, module="shap")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Models.feature_selection_woe_iv import load_historical_data
from Models.model_classes import CalibratedCreditModel, CustomerSegmenter
from Models.train_and_compare_models import split_train_val_test
from Utils.FileUtil import FileUtil

FEATURE_LABELS_VI = {
    "loan_percent_income": "Tỷ lệ khoản vay trên thu nhập (DTI)",
    "loan_grade": "Hạng tín dụng khoản vay",
    "loan_int_rate": "Lãi suất đề xuất (%/năm)",
    "person_income": "Thu nhập hàng năm",
    "person_home_ownership": "Tình trạng sở hữu nhà ở",
    "cb_person_default_on_file": "Tiền sử vỡ nợ đã ghi nhận",
    "loan_intent": "Mục đích vay vốn",
    "loan_amnt": "Số tiền đề nghị vay",
    "person_emp_length": "Thâm niên làm việc",
    "person_age": "Độ tuổi người vay",
    "cb_person_cred_hist_length": "Độ dài lịch sử tín dụng",
}


class CreditScoringExplainer:
    def __init__(self, scoring_model: CalibratedCreditModel, segmenter: CustomerSegmenter):
        self.scoring_model = scoring_model
        self.segmenter = segmenter
        self.preprocessor = scoring_model.base_pipeline.named_steps["preprocessor"]
        self.classifier = scoring_model.base_pipeline.named_steps["classifier"]
        self.explainer = shap.TreeExplainer(self.classifier)
        self.transformed_names = self.preprocessor.get_feature_names_out().tolist()
        self.reject_threshold = getattr(scoring_model, "optimal_threshold", 0.17)
        self.review_threshold = round(self.reject_threshold * 0.6, 2)

    @staticmethod
    def pd_to_credit_score(pd_prob: float) -> int:
        clipped_pd = float(np.clip(pd_prob, 1e-4, 1 - 1e-4))
        odds_good_bad = (1.0 - clipped_pd) / clipped_pd
        factor = 20.0 / np.log(2.0)
        offset = 600.0 - factor * np.log(19.0)
        raw_score = offset + factor * np.log(odds_good_bad)
        return int(np.clip(round(raw_score), 300, 850))

    def make_decision(self, pd_prob: float) -> str:
        if pd_prob < self.review_threshold:
            return "APPROVED"
        if pd_prob < self.reject_threshold:
            return "MANUAL_REVIEW"
        return "REJECTED"

    def _aggregate_shap_to_original_features(self, shap_row: np.ndarray, row_df: pd.DataFrame) -> list[dict]:
        grouped_impacts = {col: 0.0 for col in self.scoring_model.feature_names}

        for feat_name, shap_val in zip(self.transformed_names, shap_row):
            if feat_name.startswith("num__"):
                orig_col = feat_name.replace("num__", "", 1)
                if orig_col in grouped_impacts:
                    grouped_impacts[orig_col] += float(shap_val)
            elif feat_name.startswith("cat__"):
                raw_cat = feat_name.replace("cat__", "", 1)
                for orig_col in self.scoring_model.feature_names:
                    if raw_cat.startswith(f"{orig_col}_"):
                        grouped_impacts[orig_col] += float(shap_val)
                        break

        reasons = []
        for col, impact in grouped_impacts.items():
            val = row_df.iloc[0][col]
            display_val = (
                None
                if pd.isna(val)
                else (round(float(val), 4) if isinstance(val, (int, float, np.number)) else str(val))
            )
            reasons.append({
                "feature": col,
                "value": display_val,
                "shap_impact": round(impact, 4),
                "direction": "Tang rui ro" if impact > 0 else "Giam rui ro",
            })

        reasons.sort(key=lambda item: abs(item["shap_impact"]), reverse=True)
        return reasons

    def generate_adverse_action_notice(self, result: dict) -> str:
        decision = result["decision"]
        pd_pct = result["predicted_pd"] * 100
        score = result["credit_score"]
        risk_factors = [r for r in result["all_reasons"] if r["shap_impact"] > 0][:3]

        if decision == "APPROVED":
            return (
                f"THÔNG BÁO PHÊ DUYỆT TÍN DỤNG\n"
                f"Hồ sơ đạt điểm tín dụng {score}/850 (Xác suất vỡ nợ dự báo PD: {pd_pct:.2f}%, "
                f"thấp hơn ngưỡng thẩm định {self.review_threshold * 100:.0f}%)."
            )

        header = (
            "THÔNG BÁO TỪ CHỐI CẤP TÍN DỤNG (ADVERSE ACTION NOTICE)"
            if decision == "REJECTED"
            else "THÔNG BÁO CHUYỂN THẨM ĐỊNH THỦ CÔNG (MANUAL REVIEW)"
        )
        lines = [
            header,
            f"Điểm tín dụng: {score}/850 | PD dự báo: {pd_pct:.2f}% (Ngưỡng tối ưu theo ma trận chi phí: {self.reject_threshold * 100:.0f}%).",
            "Các yếu tố chính làm gia tăng rủi ro tín dụng của hồ sơ:",
        ]
        for idx, item in enumerate(risk_factors, start=1):
            label = FEATURE_LABELS_VI.get(item["feature"], item["feature"])
            lines.append(f"  {idx}. {label} (Giá trị hiện tại: {item['value']}, tác động SHAP: {item['shap_impact']:+.4f})")
        return "\n".join(lines)

    def score_and_explain(self, single_row_df: pd.DataFrame, top_n: int = 5) -> dict:
        row_input = single_row_df[self.scoring_model.feature_names].iloc[[0]]
        pd_prob = float(self.scoring_model.predict_proba(row_input)[0])
        credit_score = self.pd_to_credit_score(pd_prob)
        decision = self.make_decision(pd_prob)

        seg_df = self.segmenter.predict(row_input)
        cluster_id = int(seg_df.iloc[0]["cluster_id"])
        risk_segment = str(seg_df.iloc[0]["risk_segment"])

        X_transformed = self.preprocessor.transform(row_input)
        shap_values = self.explainer.shap_values(X_transformed)
        if isinstance(shap_values, list):
            shap_row = shap_values[1][0]
        elif shap_values.ndim == 3:
            shap_row = shap_values[0, :, 1]
        else:
            shap_row = shap_values[0]

        all_reasons = self._aggregate_shap_to_original_features(shap_row, row_input)
        result = {
            "predicted_pd": round(pd_prob, 4),
            "credit_score": credit_score,
            "cluster_id": cluster_id,
            "risk_segment": risk_segment,
            "decision": decision,
            "top_reasons": all_reasons[:top_n],
            "all_reasons": all_reasons,
        }
        result["adverse_action_notice"] = self.generate_adverse_action_notice(result)
        return result


if __name__ == "__main__":
    scoring_model = FileUtil.load_model(PROJECT_ROOT / "Models" / "credit_scoring_calibrated.pkl")
    segmenter = FileUtil.load_model(PROJECT_ROOT / "Models" / "kmeans_segmentation.pkl")
    xai = CreditScoringExplainer(scoring_model, segmenter)

    df = load_historical_data(password="@Obama123")
    X = df.drop(columns=["loan_status"])
    y = df["loan_status"].astype(int)
    _, _, X_test, _, _, y_test = split_train_val_test(X, y)

    test_pd = scoring_model.predict_proba(X_test)
    approved_mask = (y_test == 0) & (test_pd < xai.review_threshold)
    rejected_mask = (y_test == 1) & (test_pd >= xai.reject_threshold)

    sample_cases = [
        ("HO SO AN TOAN (Actual=0)", approved_mask if approved_mask.any() else (y_test == 0)),
        ("HO SO VO NO (Actual=1)", rejected_mask if rejected_mask.any() else (y_test == 1)),
    ]

    for label, idx_mask in sample_cases:
        sample_df = X_test[idx_mask].iloc[[0]]
        res = xai.score_and_explain(sample_df)
        print(f"\n=== {label} ===")
        print(res["adverse_action_notice"])