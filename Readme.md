@'
# CreditScoring_XAI – Hệ thống Chấm điểm Tín dụng & Giải thích XAI (PyQt6 + MySQL)

Hệ thống hỗ trợ quyết định thẩm định tín dụng tiêu dùng số tích hợp học máy nhạy chi phí (**LightGBM + Isotonic Calibration**), phân khúc khách hàng không giám sát (**K-Means**, $k=3$) và giải thích quyết định minh bạch (**TreeSHAP**).

## 1. Cài đặt thư viện
~~~bash
pip install pandas numpy scikit-learn lightgbm xgboost imbalanced-learn shap matplotlib plotly openpyxl mysql-connector-python PyQt6
~~~

## 2. Cấu hình và Khởi tạo Cơ sở dữ liệu MySQL
1. Mở **MySQL Workbench**, chạy toàn bộ script `Database/credit_scoring_db.sql` để tạo CSDL `credit_scoring_db` (gồm 3 bảng: `applicants`, `loan_applications`, `scoring_results`).
2. Cấu hình mật khẩu kết nối MySQL qua biến môi trường `MYSQL_PASSWORD` hoặc chỉnh trực tiếp tại `Connectors/Connector.py`.
3. Nạp `32,408` hồ sơ lịch sử sạch vào MySQL:
~~~bash
python Database/import_cleaned_data_to_sql.py
~~~

## 3. Chạy Ứng dụng Desktop (PyQt6)
Hai mô hình đã huấn luyện sẵn được lưu tại `Models/credit_scoring_calibrated.pkl` và `Models/kmeans_segmentation.pkl`. Chạy giao diện chính bằng lệnh:
~~~bash
python App/MainWindowEx.py
~~~

## 4. Tái lập Quy trình Phân tích & Huấn luyện (Tùy chọn)
1. `python Data/prepare_credit_dataset.py` – Lọc GIGO ra `Data/credit_risk_cleaned.csv`.
2. `python Models/eda_analysis.py` – Thống kê mô tả, IQR Boxplot (`fig8`) và biểu đồ 3D K-Means (`fig9`).
3. `python Models/feature_selection_woe_iv.py` – Sàng lọc đặc trưng bằng WOE & IV.
4. `python Models/benchmark_rq3_cost_matrix.py` – Đối chứng 11 cấu hình (`Cost-Sensitive` vs. `SMOTE`) và tối ưu ngưỡng cắt.
5. `python Models/shap_stability_rq3.py` – Kiểm định độ ổn định SHAP (RQ3) và xuất Beeswarm (`fig7`).
6. `python Models/calibrate_and_save_model.py` – Hiệu chỉnh xác suất Isotonic 5-Fold CV và lưu `.pkl`.
7. `python Models/kmeans_segmentation.py` – Huấn luyện phân khúc K-Means ($k=3$) và lưu `.pkl`.
8. `python Models/xai_shap_explainer.py` – Kiểm thử giải thích cục bộ và sinh *Adverse Action Notice*.
'@ | Set-Content -Path Readme.md -Encoding UTF8
git add Readme.md
git commit -m "Update Readme.md for MainWindowEx.py and dependencies"
git push