# Phân nhóm khách hàng theo hành vi mua sắm bằng thuật toán K-Means

Dự án **Ứng dụng thuật toán K-Means Clustering để khảo sát và phân nhóm hành vi mua sắm khách hàng**, thực nghiệm trên bộ dữ liệu **Mall Customer Segmentation Data** (`Mall_Customers.csv`, 200 khách hàng).

Thuật toán K-Means (kèm khởi tạo `k-means++`) được **tự cài đặt hoàn toàn bằng NumPy**; `scikit-learn` chỉ được dùng để chuẩn hóa `StandardScaler`, tính chỉ số đánh giá nội tại (`Silhouette`, `Davies-Bouldin`) và kiểm chứng độ trùng khớp (`Adjusted Rand Index = 1.0000`).

## Cấu trúc thư mục

```text
kmeans-customer-segmentation/
├── Mall_Customers.csv                  # Dữ liệu gốc (200 khách hàng, 5 thuộc tính)
├── kmeans_phan_nhom.py                 # File chạy chính (CLI 5 bước + tùy chọn dự đoán KH mới)
├── requirements.txt                    # Thư viện và phiên bản tối thiểu
├── README.md                           # Tài liệu hướng dẫn dự án
├── src/                                # Mã nguồn tách module theo quy trình khoa học
│   ├── __init__.py                     # Export các hàm chính
│   ├── config.py                       # Cấu hình tập trung (KMeansConfig, tên cột, bảng chiến lược)
│   ├── data_processing.py              # Bước 1 & 2: đọc, kiểm tra dữ liệu, EDA, StandardScaler
│   ├── kmeans_core.py                  # Bước 3: K-Means thuần NumPy (k-means++, gán cụm, cập nhật tâm)
│   ├── evaluation.py                   # Bước 4 & 5: khảo sát K, đối chứng 2D vs 3D, kiểm chứng sklearn, diễn giải nhóm
│   └── visualization.py                # Vẽ 3 biểu đồ PNG chuẩn báo cáo
├── tests/                              # Kiểm thử đơn vị xác minh tính đúng đắn toán học
│   └── test_kmeans.py
└── ket_qua/                            # Bảng CSV và biểu đồ PNG tự động sinh ra
    ├── khao_sat_k.csv
    ├── so_sanh_2d_va_3d.csv
    ├── dac_diem_nhom.csv
    ├── khach_hang_da_phan_nhom.csv
    ├── hinh_1_phan_bo_du_lieu.png
    ├── hinh_2_elbow_silhouette.png
    └── hinh_3_ket_qua_phan_cum.png
```

## Cài đặt và chạy chương trình

```bash
pip install -r requirements.txt
python kmeans_phan_nhom.py
```

### Các tùy chọn dòng lệnh mở rộng

- Dự đoán nhóm cho một khách hàng mới (ví dụ thu nhập `85 k$`, điểm chi tiêu `20`):
  ```bash
  python kmeans_phan_nhom.py --predict 85 20
  ```
- Chạy thử với một số cụm `K` cụ thể (trong khoảng `2..10`):
  ```bash
  python kmeans_phan_nhom.py --k 5 --seed 42
  ```

### Chạy bộ kiểm thử đơn vị (Unit Tests)

```bash
python -m unittest discover -s tests -v
```

## Quy trình khoa học trong mã nguồn

1. **Kiểm tra & mô tả dữ liệu (`src/data_processing.py`)**: kiểm tra thiếu giá trị, trùng lặp, kiểu dữ liệu số, ngoại lai theo quy tắc `1,5 × IQR`, vẽ phân bố 3 biến số kèm đường trung bình.
2. **Tiền xử lý (`src/data_processing.py`)**: loại bỏ `CustomerID` và `Gender`, chọn 2 đặc trưng hành vi (`Annual Income (k$)`, `Spending Score (1-100)`), chuẩn hóa z-score bằng `StandardScaler`.
3. **Khảo sát số cụm `K` & đối chứng 2D vs 3D (`src/evaluation.py`)**: chạy K-Means tự cài đặt với `K = 2..10`, đánh giá đồng thời bằng `WCSS` (Elbow), `Silhouette` và `Davies-Bouldin`, đồng thời đối chứng trực tiếp với phương án 3 đặc trưng (`+ Age`).
4. **Phân cụm & kiểm chứng độc lập (`src/kmeans_core.py`, `src/evaluation.py`)**: chuẩn hóa thứ tự nhãn nhóm theo thu nhập và chi tiêu, đối chiếu `WCSS` và `Adjusted Rand Index` với `sklearn.cluster.KMeans` cùng siêu tham số.
5. **Diễn giải & gợi ý chiến lược (`src/evaluation.py`, `src/visualization.py`)**: thống kê đặc điểm trung bình từng cụm, đặt tên phân khúc, đề xuất chiến lược kinh doanh và xuất biểu đồ phân cụm.

## Kết quả thực nghiệm nổi bật

- **Chọn số cụm tối ưu `K = 5`**: đồng thuận trên cả 3 tiêu chí — điểm khuỷu Elbow `WCSS = 65.57`, `Silhouette = 0.5547` (cao nhất) và `Davies-Bouldin = 0.5722` (thấp nhất).
- **Đối chứng 2 đặc trưng vs 3 đặc trưng (`+ Age`)**: phương án 3 đặc trưng chỉ đạt `Silhouette = 0.4284` tại `K = 6` (`Davies-Bouldin = 0.8254`), khẳng định chọn 2 đặc trưng hành vi là phù hợp hơn.
- **Kiểm chứng với `scikit-learn`**: hội tụ sau `10` vòng lặp, `WCSS = 65.5684` (chênh lệch `0.000000`), `Adjusted Rand Index = 1.0000`.

| Nhóm | Tên phân khúc | Số KH | Tỉ lệ | Tuổi TB | Thu nhập TB (k$) | Chi tiêu TB | Tỉ lệ nữ | Chiến lược đề xuất |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | Thận trọng | 23 | 11.5% | 45.2 | 26.3 | 20.9 | 60.9% | Giảm giá, combo tiết kiệm |
| 2 | Hào phóng | 22 | 11.0% | 25.3 | 25.7 | 79.4 | 59.1% | Tích điểm, chương trình giữ chân khách hàng |
| 3 | Phổ thông | 81 | 40.5% | 42.7 | 55.3 | 49.5 | 59.3% | Khuyến mãi định kỳ, gợi ý sản phẩm tăng giá trị đơn hàng |
| 4 | Tiềm năng | 35 | 17.5% | 41.1 | 88.2 | 17.1 | 45.7% | Khuyến mãi có mục tiêu, kích thích nhu cầu mua sắm |
| 5 | Cao cấp | 39 | 19.5% | 32.7 | 86.5 | 82.1 | 53.8% | Ưu đãi VIP, giới thiệu sản phẩm cao cấp |

### Biểu đồ trực quan

![Phân bố dữ liệu khách hàng](ket_qua/hinh_1_phan_bo_du_lieu.png)

![Phương pháp Elbow và hệ số Silhouette](ket_qua/hinh_2_elbow_silhouette.png)

![Kết quả phân cụm K-Means với K = 5](ket_qua/hinh_3_ket_qua_phan_cum.png)
