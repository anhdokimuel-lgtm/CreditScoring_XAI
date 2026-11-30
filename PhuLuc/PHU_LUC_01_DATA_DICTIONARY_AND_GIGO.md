**PHỤ LỤC 01: TỪ ĐIỂN DỮ LIỆU VÀ QUY TRÌNH KIỂM SOÁT GIGO**

**1. Tổng quan bộ dữ liệu**
- *Nguồn dữ liệu thô:* `Data/credit_risk_dataset.csv` (32,581 bản ghi, 12 biến).
- *Dữ liệu sau làm sạch:* `Data/credit_risk_cleaned.csv` (32,408 bản ghi, 12 biến; giữ lại 99.47% dữ liệu gốc).
- *Script thực thi:* `Data/prepare_credit_dataset.py`.
- *Phân phối biến mục tiêu (`loan_status`):* Tỷ lệ vỡ nợ (`loan_status = 1`) đạt **21.87%** (tương đương mức gốc 21.82%, không gây lệch phân phối mẫu).

**2. Từ điển dữ liệu (Data Dictionary)**

| STT | Tên biến | Kiểu dữ liệu | Ý nghĩa nghiệp vụ tín dụng | Miền giá trị / Ghi chú |
|---:|---|---|---|---|
| 1 | `person_age` | Số nguyên (`int`) | Tuổi của người đề nghị vay | 20 – 90 (sau lọc GIGO `[18, 90]`) |
| 2 | `person_income` | Số nguyên (`int`) | Thu nhập hàng năm của người vay (USD) | 4,000 – 6,000,000 (`> 0`) |
| 3 | `person_home_ownership` | Chuỗi (`str`) | Tình trạng sở hữu nhà ở | `RENT`, `MORTGAGE`, `OWN`, `OTHER` |
| 4 | `person_emp_length` | Số thực (`float`) | Số năm kinh nghiệm làm việc | `>= 0` và `<= person_age - 14`; cho phép `NULL` |
| 5 | `loan_intent` | Chuỗi (`str`) | Mục đích khoản vay | `EDUCATION`, `MEDICAL`, `VENTURE`, `PERSONAL`, `DEBTCONSOLIDATION`, `HOMEIMPROVEMENT` |
| 6 | `loan_grade` | Chuỗi (`str`) | Hạng tín dụng nội bộ của khoản vay | `A`, `B`, `C`, `D`, `E`, `F`, `G` |
| 7 | `loan_amnt` | Số nguyên (`int`) | Số tiền đề nghị vay (USD) | 500 – 35,000 (`> 0`) |
| 8 | `loan_int_rate` | Số thực (`float`) | Lãi suất khoản vay (%/năm) | 5.42 – 23.22 (`> 0`); cho phép `NULL` |
| 9 | `loan_status` | Nhị phân (`0/1`) | Trạng thái vỡ nợ (**biến mục tiêu**) | `0`: Không vỡ nợ, `1`: Vỡ nợ |
| 10 | `loan_percent_income` | Số thực (`float`) | Tỷ lệ khoản vay trên thu nhập năm | 0.00 – 0.83 |
| 11 | `cb_person_default_on_file` | Chuỗi (`str`) | Tiền sử từng vỡ nợ được ghi nhận | `N` (Chưa từng), `Y` (Đã từng) |
| 12 | `cb_person_cred_hist_length` | Số nguyên (`int`) | Độ dài lịch sử tín dụng (năm) | 2 – 30 |

**3. Quy trình kiểm soát chất lượng dữ liệu (GIGO Rules)**
1. *Chuẩn hóa chuỗi:* Loại bỏ khoảng trắng thừa ở đầu và cuối các biến phân loại trước khi kiểm tra trùng lặp.
2. *Loại bỏ bản ghi trùng lặp:* Phát hiện và loại bỏ **165** bản ghi trùng khớp hoàn toàn trên tất cả 12 cột.
3. *Kiểm tra ngưỡng tuổi (`person_age`):* Áp dụng quy tắc `18 <= person_age <= 90`, loại **6** bản ghi có độ tuổi phi thực tế (94, 123, 144 tuổi).
4. *Kiểm tra thâm niên làm việc (`person_emp_length`):* Áp dụng quy tắc `0 <= person_emp_length <= 60` và `person_emp_length <= person_age - 14` (tính từ độ tuổi lao động bán thời gian/học nghề tối thiểu là 14 tuổi). Quy tắc này loại đúng **2** bản ghi lỗi nhập liệu (`123.0` năm kinh nghiệm) và bảo toàn **7,834** bản ghi khách hàng trẻ bắt đầu làm việc từ 14–17 tuổi để tránh thiên lệch chọn mẫu.
5. *Kiểm tra giá trị dương:* Xác nhận thu nhập (`person_income > 0`), số tiền vay (`loan_amnt > 0`) và lãi suất (`loan_int_rate > 0`) có **0** bản ghi vi phạm.
- *Tổng kết lọc GIGO:* Loại tổng cộng **173** bản ghi trên 32,581 bản ghi gốc.

**4. Chiến lược xử lý dữ liệu thiếu (Chống Data Leakage)**
Trong tập dữ liệu sạch `credit_risk_cleaned.csv`, hai biến còn giá trị thiếu (`NaN`/`NULL`) là `person_emp_length` (**887** bản ghi, ~2.74%) và `loan_int_rate` (**3,093** bản ghi, ~9.54%).

Thay vì điền giá trị thiếu trên toàn bộ tập dữ liệu trước khi lưu trữ, các giá trị thiếu được giữ nguyên dưới dạng `NULL` trong cơ sở dữ liệu nhằm tránh rò rỉ dữ liệu (*Data Leakage*) từ tập kiểm định sang tập huấn luyện. Việc điền giá trị thiếu sẽ được thực hiện thông qua bộ biến đổi (`Imputer`) huấn luyện độc lập trên tập Train ở giai đoạn xây dựng mô hình.