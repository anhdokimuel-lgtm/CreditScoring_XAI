# CreditScoring_XAI

Hệ thống chấm điểm tín dụng tiêu dùng (Credit Scoring) tích hợp Explainable AI (TreeSHAP), hiệu chỉnh xác suất (Probability Calibration), phân khúc khách hàng bằng K-Means và giao diện PyQt6 kết nối MySQL.

## Cấu trúc thư mục

- `App/`: Giao diện PyQt6 (`MainWindow.ui`, `MainWindowEx.py`).
- `Connectors/`: Kết nối và giao dịch ACID với MySQL (`Connector.py`).
- `Data/`: Tiền xử lý dữ liệu và kiểm tra GIGO (`prepare_credit_dataset.py`).
- `Database/`: Lược đồ CSDL 3NF (`credit_scoring_db.sql`) và script nạp dữ liệu (`import_cleaned_data_to_sql.py`).
- `Models/`: Huấn luyện, hiệu chỉnh PD, phân khúc K-Means và giải thích TreeSHAP.
- `Utils/`: Tiện ích đọc/ghi mô hình (`FileUtil.py`).

## Cài đặt môi trường

```bash
pip install -r requirements.txt