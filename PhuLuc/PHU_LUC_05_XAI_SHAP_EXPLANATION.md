**PHỤ LỤC 05: GIẢI THÍCH QUYẾT ĐỊNH TÍN DỤNG BẰNG SHAP (EXPLAINABLE AI)**

**1. Cơ chế giải thích và quy đổi điểm**
- *Script thực thi:* `Models/xai_shap_explainer.py`.
- *Phương pháp XAI:* Sử dụng `shap.TreeExplainer` trên mô hình `LightGBM`, sau đó tổng hợp giá trị đóng góp SHAP từ các cột đã mã hóa (*One-Hot*) về đúng **11 biến gốc** và biểu diễn trực quan bằng biểu đồ thanh ngang trên giao diện PyQt6.
- *Quy đổi điểm tín dụng (Scorecard):* Quy đổi xác suất vỡ nợ đã hiệu chỉnh (`PD` giới hạn trong `[0.001, 0.999]`) về thang điểm `[300, 850]` với `PDO = 20`, điểm gốc `600` tại tỷ lệ `Odds = 1:19`.
- *Ngưỡng ra quyết định theo ma trận chi phí (`FN = 5, FP = 1`):* `APPROVED` (`PD < 0.10`), `MANUAL_REVIEW` (`0.10 <= PD < 0.17`), `REJECTED` (`PD >= 0.17`).

**2. Minh họa giải thích cục bộ và Thông báo quyết định (Adverse Action Notice) trên tập Test**

*Trường hợp 1: Hồ sơ an toàn (`Actual = 0`)*
- Kết quả: `PD = 8.98%` | `Credit Score = 582/850` | `Decision = APPROVED`.
- Thông báo tự động: Hồ sơ đạt điểm tín dụng `582/850` (xác suất vỡ nợ dự báo `PD = 8.98%`, thấp hơn ngưỡng thẩm định `10%`), đủ điều kiện phê duyệt tín dụng.

*Trường hợp 2: Hồ sơ vỡ nợ (`Actual = 1`)*
- Kết quả: `PD = 99.90%` (giới hạn trên) | `Credit Score = 316/850` | `Decision = REJECTED`.
- Thông báo từ chối cấp tín dụng (*Adverse Action Notice*): Vượt ngưỡng tối ưu theo ma trận chi phí (`17%`). Ba yếu tố SHAP chính làm gia tăng rủi ro tín dụng của hồ sơ gồm:
  1. Tỷ lệ khoản vay trên thu nhập (`loan_percent_income = 0.33`): `+4.0711` (Tăng rủi ro)
  2. Tình trạng sở hữu nhà ở (`person_home_ownership = RENT`): `+1.5283` (Tăng rủi ro)
  3. Mục đích vay vốn (`loan_intent = DEBTCONSOLIDATION`): `+0.3281` (Tăng rủi ro)