**PHỤ LỤC 02: THIẾT KẾ CƠ SỞ DỮ LIỆU VÀ KẾT QUẢ NẠP DỮ LIỆU**

**1. Thông số kết nối và khởi tạo**
- *Hệ quản trị:* MySQL 8.0 (`localhost:3306`).
- *Tên cơ sở dữ liệu:* `credit_scoring_db` (bảng mã `utf8mb4_unicode_ci`).
- *Script khởi tạo:* `Database/credit_scoring_db.sql`.
- *Module kết nối Python:* `Connectors/Connector.py` (sử dụng `mysql-connector-python`).

**2. Cấu trúc các bảng (Database Schema)**

*Bảng 1: `applicants` (Hồ sơ người vay)*
- `applicant_id` (`INT`, `AUTO_INCREMENT`, `PRIMARY KEY`): Mã định danh người vay.
- `person_age` (`INT`, `NOT NULL`): Tuổi người vay.
- `person_income` (`DECIMAL(15,2)`, `NOT NULL`): Thu nhập năm.
- `person_home_ownership` (`VARCHAR(20)`, `NOT NULL`): Tình trạng nhà ở.
- `person_emp_length` (`DECIMAL(5,2)`, `NULL`): Thâm niên làm việc (cho phép `NULL` theo Hướng A).
- `cb_person_default_on_file` (`CHAR(1)`, `NOT NULL`): Lịch sử vỡ nợ trên hệ thống (`Y`/`N`).
- `cb_person_cred_hist_length` (`INT`, `NOT NULL`): Độ dài lịch sử tín dụng (năm).
- `created_at` (`TIMESTAMP`, `DEFAULT CURRENT_TIMESTAMP`): Thời điểm tạo bản ghi.

*Bảng 2: `loan_applications` (Hồ sơ đề nghị vay)*
- `loan_id` (`INT`, `AUTO_INCREMENT`, `PRIMARY KEY`): Mã hồ sơ vay.
- `applicant_id` (`INT`, `NOT NULL`, `FOREIGN KEY` tham chiếu `applicants.applicant_id`, `ON DELETE CASCADE`): Liên kết người vay.
- `loan_intent` (`VARCHAR(30)`, `NOT NULL`): Mục đích vay.
- `loan_grade` (`CHAR(1)`, `NOT NULL`, `INDEX idx_loan_grade`): Hạng tín dụng (`A`–`G`).
- `loan_amnt` (`DECIMAL(15,2)`, `NOT NULL`): Số tiền đề nghị vay.
- `loan_int_rate` (`DECIMAL(5,2)`, `NULL`): Lãi suất năm (cho phép `NULL` theo Hướng A).
- `loan_percent_income` (`DECIMAL(5,4)`, `NOT NULL`): Tỷ lệ khoản vay trên thu nhập.
- `loan_status` (`TINYINT`, `NULL`, `CHECK (loan_status IN (0, 1))`, `INDEX idx_loan_status`): Nhãn vỡ nợ thực tế (`NULL` đối với hồ sơ mới chờ thẩm định).
- `data_source` (`VARCHAR(20)`, `NOT NULL`, `DEFAULT 'HISTORICAL'`): Nguồn hồ sơ (`HISTORICAL` hoặc `APP_ENTRY`).
- `created_at` (`TIMESTAMP`, `DEFAULT CURRENT_TIMESTAMP`): Thời điểm tạo hồ sơ vay.

*Bảng 3: `scoring_results` (Kết quả chấm điểm và giải thích XAI)*
- `scoring_id` (`INT`, `AUTO_INCREMENT`, `PRIMARY KEY`): Mã lượt chấm điểm.
- `loan_id` (`INT`, `NOT NULL`, `FOREIGN KEY` tham chiếu `loan_applications.loan_id`, `ON DELETE CASCADE`): Liên kết hồ sơ vay.
- `model_version` (`VARCHAR(50)`, `NOT NULL`): Phiên bản mô hình chấm điểm.
- `predicted_pd` (`DECIMAL(6,4)`, `NOT NULL`): Xác suất vỡ nợ dự báo (Probability of Default).
- `credit_score` (`INT`, `NULL`): Điểm tín dụng quy đổi.
- `cluster_id` (`TINYINT`, `NULL`): Mã cụm phân khúc rủi ro từ K-Means.
- `risk_segment` (`VARCHAR(30)`, `NULL`): Nhãn phân khúc rủi ro.
- `decision` (`VARCHAR(20)`, `NOT NULL`, `INDEX idx_scoring_decision`): Quyết định tín dụng (`APPROVED`, `REJECTED`, `MANUAL_REVIEW`).
- `shap_top_reasons` (`JSON`, `NULL`): Danh sách các biến đóng góp chính từ SHAP giải thích quyết định.
- `scored_at` (`TIMESTAMP`, `DEFAULT CURRENT_TIMESTAMP`): Thời điểm chấm điểm.

**3. Kết quả đối chiếu nạp dữ liệu lịch sử**
- *Script thực thi:* `Database/import_cleaned_data_to_sql.py` (nạp theo lô `batch_size = 2000` từ `Data/credit_risk_cleaned.csv`).
- `applicants`: **32,408** bản ghi (`person_emp_length IS NULL`: **887**).
- `loan_applications`: **32,408** bản ghi (`loan_int_rate IS NULL`: **3,093**, tỷ lệ `loan_status = 1` là **21.87%**).