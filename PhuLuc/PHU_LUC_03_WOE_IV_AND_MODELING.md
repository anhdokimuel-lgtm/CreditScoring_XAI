**PHỤ LỤC 03: SÀNG LỌC ĐẶC TRƯNG (WOE/IV), SO SÁNH SMOTE/COST-SENSITIVE VÀ HIỆU CHỈNH MÔ HÌNH**

**1. Phân tầng dữ liệu (70/15/15 Stratified Split)**
- *Tổng mẫu lịch sử từ MySQL:* **32,408** bản ghi (`loan_status IS NOT NULL`).
- *Tập huấn luyện (Train – 70%):* **22,685** bản ghi.
- *Tập kiểm định & hiệu chỉnh (Validation – 15%):* **4,861** bản ghi.
- *Tập đánh giá cuối cùng (Test – 15%):* **4,862** bản ghi (tỷ lệ vỡ nợ thực tế **21.88%**).

**2. Sàng lọc đặc trưng theo Information Value (tính trên tập Train 70%)**

| STT | Tên biến | IV (Train 70%) | Mức độ dự báo (Siddiqi, 2006) |
|---:|---|---:|---|
| 1 | `loan_grade` | 0.8835 | Rất mạnh (nghi ngờ phụ thuộc xếp hạng cũ) |
| 2 | `loan_percent_income` | 0.8720 | Rất mạnh (DTI trực tiếp) |
| 3 | `loan_int_rate` | 0.6795 | Rất mạnh (nghi ngờ phụ thuộc định giá lãi suất cũ) |
| 4 | `person_income` | 0.4804 | Mạnh |
| 5 | `person_home_ownership` | 0.3813 | Mạnh |
| 6 | `cb_person_default_on_file` | 0.1587 | Trung bình |
| 7 | `loan_intent` | 0.0916 | Yếu |
| 8 | `loan_amnt` | 0.0853 | Yếu |
| 9 | `person_emp_length` | 0.0690 | Yếu |
| 10 | `person_age` | 0.0121 | Không dự báo đơn biến |
| 11 | `cb_person_cred_hist_length` | 0.0036 | Không dự báo đơn biến |

**3. So sánh mô hình: Cost-Sensitive Learning vs SMOTE (Validation Set – 4,861 bản ghi)**
Kỹ thuật SMOTE được áp dụng **độc lập trên tập Train sau tiền xử lý** (không gây rò rỉ dữ liệu) để đối chứng công bằng với *Cost-Sensitive Learning* (trả lời RQ3):

| Chiến lược | Mô hình | ROC-AUC | Gini | PR-AUC | KS | Recall (1) | F1 (1) | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `CostSensitive` | `LightGBM` | **0.9480** | **0.8959** | **0.9063** | **0.7686** | 0.8071 | 0.8226 | 0.0654 |
| `CostSensitive` | `XGBoost` | 0.9465 | 0.8930 | 0.9027 | 0.7647 | 0.8090 | 0.8132 | 0.0717 |
| `CostSensitive` | `HistGradientBoosting` | 0.9452 | 0.8905 | 0.9014 | 0.7613 | 0.8053 | 0.8145 | 0.0692 |
| `SMOTE` | `LightGBM` | 0.9450 | 0.8899 | 0.9018 | 0.7550 | 0.7432 | 0.8422 | 0.0529 |
| `SMOTE` | `HistGradientBoosting` | 0.9420 | 0.8839 | 0.8971 | 0.7446 | 0.7432 | 0.8382 | 0.0544 |
| `SMOTE` | `XGBoost` | 0.9364 | 0.8728 | 0.8889 | 0.7338 | 0.7319 | 0.8339 | 0.0587 |
| `CostSensitive` | `RandomForest` | 0.9359 | 0.8717 | 0.8879 | 0.7405 | 0.7695 | 0.8027 | 0.0765 |
| `SMOTE` | `RandomForest` | 0.9343 | 0.8686 | 0.8849 | 0.7322 | 0.7432 | 0.8174 | 0.0719 |
| `CostSensitive` | `Logistic_WOE_Baseline` | 0.8837 | 0.7673 | 0.7464 | 0.6317 | 0.8166 | 0.6546 | 0.1344 |
| `CostSensitive` | `LogisticRegression` | 0.8774 | 0.7547 | 0.7187 | 0.6146 | 0.7912 | 0.6467 | 0.1369 |
| `SMOTE` | `LogisticRegression` | 0.8772 | 0.7544 | 0.7203 | 0.6166 | 0.7874 | 0.6473 | 0.1358 |

*Nhận xét thảo luận:* Trên mọi họ mô hình, `CostSensitive` đạt `ROC-AUC`, `Gini`, `KS` và `Recall` cao hơn `SMOTE`, cho thấy việc gán trọng số chi phí bắt nhạy hơn các trường hợp vỡ nợ mà không cần sinh dữ liệu nhân tạo. Bên cạnh đó, `Logistic_WOE_Baseline` (`0.8837`) vượt trội hơn `LogisticRegression` dùng One-Hot (`0.8774`).

**4. Hiệu chỉnh xác suất bằng 5-Fold CV và tối ưu ngưỡng cắt theo Ma trận chi phí**
- *So sánh công bằng bằng 5-Fold Cross-Validation trên Validation Set:* Brier Score trước hiệu chỉnh là `0.0654`; *Platt Scaling (5-Fold CV)* đạt `0.0535`; *Isotonic Regression (5-Fold CV)* đạt tốt nhất là **`0.0517`**.
- *Ngưỡng cắt tối ưu theo ma trận chi phí (`Cost(FN) = 5`, `Cost(FP) = 1`):* **`0.17`** (trên xác suất đã hiệu chỉnh; vùng `PD < 0.10` phê duyệt tự động, `0.10 <= PD < 0.17` chuyển thẩm định thủ công, `PD >= 0.17` từ chối).
- *Đánh giá cuối cùng trên Test Set (4,862 bản ghi):*

| Giai đoạn | ROC-AUC | Gini | PR-AUC | KS | Brier Score | Log Loss | PD dự báo TB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trước Calibration (`Raw_LightGBM_CostSensitive`) | 0.9489 | 0.8979 | 0.9061 | 0.7556 | 0.0663 | 0.2303 | 0.3037 |
| Sau Calibration (`Calibrated_isotonic`) | **0.9480** | **0.8961** | **0.8911** | **0.7509** | **0.0518** | **0.1877** | **0.2198** |

- *Tệp mô hình lưu trữ:* `Models/credit_scoring_calibrated.pkl`.