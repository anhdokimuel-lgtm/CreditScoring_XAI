**HƯỚNG DẪN CHẠY HỆ THỐNG CREDITSCORING_XAI**

1. Cài đặt thư viện cần thiết: `pip install pandas numpy scikit-learn shap mysql-connector-python PyQt6`
2. Mở MySQL Workbench, chạy file `Database/credit_scoring_db.sql` để khởi tạo cơ sở dữ liệu `credit_scoring_db`.
3. Chạy `python Database/import_cleaned_data_to_sql.py` để nạp 32,408 hồ sơ lịch sử vào MySQL.
4. Chạy `python App/credit_scoring_app.py` để mở giao diện thẩm định và giải thích XAI (hai mô hình `.pkl` đã được huấn luyện và lưu sẵn trong thư mục `Models/`).