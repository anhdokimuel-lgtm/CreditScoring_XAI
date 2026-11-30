**PHỤ LỤC 04: PHÂN KHÚC HỒ SƠ KHÁCH HÀNG BẰNG K-MEANS**

**1. Thiết lập mô hình phân cụm**
- *Tập dữ liệu huấn luyện:* **22,685** bản ghi tập Train (tuyệt đối không đưa nhãn `loan_status` hay `PD` vào quá trình phân cụm; K-Means chỉ phân nhóm theo đặc trưng nhân khẩu học và quy mô khoản vay).
- *Biến đầu vào (7 biến số chuẩn hóa `StandardScaler`):* `person_age`, `person_income`, `person_emp_length`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`, `cb_person_cred_hist_length`.
- *Script và tệp mô hình:* `Models/kmeans_segmentation.py` → `Models/kmeans_segmentation.pkl`.

**2. Lựa chọn số cụm tối ưu (`k`) theo Đạo hàm bậc hai**

| Số cụm (`k`) | Inertia | Đạo hàm bậc hai | Silhouette Score |
|---:|---:|---:|---:|
| 2 | 129,700.3 | — | 0.2734 |
| **3** | **108,995.7** | **10,483.0** | **0.2166** |
| 4 | 98,774.1 | 1,601.3 | 0.2228 |
| 5 | 90,153.8 | 1,326.3 | 0.1676 |
| 6 | 82,859.8 | — | 0.1774 |

Chọn **`k = 3`** theo đúng tiêu chí **đạo hàm bậc hai lớn nhất (`10,483.0`)** tại điểm gãy Elbow rõ rệt nhất.

**3. Hồ sơ đặc trưng 3 phân khúc khách hàng (`k = 3`)**

| Cluster ID | Nhãn phân khúc | Số lượng | Tỷ lệ vỡ nợ lịch sử | Tuổi TB | Thu nhập TB | Khoản vay TB | DTI TB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `LARGE_LOAN_HIGH_DTI` | 6,366 | 39.07% | 26.02 | 63,958.14 | 16,041.97 | 0.29 |
| 1 | `MATURE_AFFLUENT_SEGMENT` | 3,587 | 16.59% | 38.20 | 89,302.06 | 9,981.96 | 0.15 |
| 2 | `YOUNG_SMALL_LOAN` | 12,732 | 14.76% | 25.58 | 60,155.66 | 6,273.65 | 0.12 |