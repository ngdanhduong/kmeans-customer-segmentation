"""Cấu hình tập trung cho đề tài phân nhóm khách hàng bằng K-Means."""

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "Mall_Customers.csv"
OUTPUT_DIR = BASE_DIR / "ket_qua"

# Tên các cột chuẩn của bộ dữ liệu Mall Customer Segmentation Data (Kaggle)
COL_ID = "CustomerID"
COL_GENDER = "Gender"
COL_AGE = "Age"
COL_INCOME = "Annual Income (k$)"
COL_SPENDING = "Spending Score (1-100)"
NUMERIC_COLS: tuple[str, ...] = (COL_AGE, COL_INCOME, COL_SPENDING)

# Bộ đặc trưng chính (2D) và bộ đặc trưng mở rộng (3D) dùng để đối chứng
DEFAULT_FEATURES: tuple[str, ...] = (COL_INCOME, COL_SPENDING)
EXTENDED_FEATURES_3D: tuple[str, ...] = (COL_AGE, COL_INCOME, COL_SPENDING)

# Ngưỡng độ lệch chuẩn để phân mức "thấp" / "trung bình" / "cao" khi diễn giải cụm
LEVEL_RANK: dict[str, int] = {"thấp": 0, "trung bình": 1, "cao": 2}

# Bảng ánh xạ (mức thu nhập, mức chi tiêu) -> (tên nhóm, gợi ý chiến lược)
SEGMENT_PROFILES: dict[tuple[str, str], tuple[str, str]] = {
    ("cao", "cao"): (
        "Cao cấp",
        "Ưu đãi VIP, giới thiệu sản phẩm cao cấp",
    ),
    ("cao", "thấp"): (
        "Tiềm năng",
        "Khuyến mãi có mục tiêu, kích thích nhu cầu mua sắm",
    ),
    ("trung bình", "trung bình"): (
        "Phổ thông",
        "Khuyến mãi định kỳ, gợi ý sản phẩm để tăng giá trị đơn hàng",
    ),
    ("thấp", "thấp"): (
        "Thận trọng",
        "Giảm giá, combo tiết kiệm",
    ),
    ("thấp", "cao"): (
        "Hào phóng",
        "Tích điểm, chương trình giữ chân khách hàng",
    ),
}

# Bảng màu phân biệt tốt cho người mù màu + ký hiệu điểm riêng cho từng cụm
COLORS: tuple[str, ...] = (
    "#2a78d6",
    "#e34948",
    "#1baf7a",
    "#eda100",
    "#008300",
    "#6250d6",
    "#e87ba4",
    "#eb6834",
)
MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "*", "h", "<", ">")
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e4e3df"


@dataclass(frozen=True)
class KMeansConfig:
    """Tham số thực nghiệm K-Means được gom vào một cấu trúc bất biến."""

    features: tuple[str, ...] = DEFAULT_FEATURES
    k_range: tuple[int, ...] = tuple(range(2, 11))
    n_init: int = 10           # Số lần khởi tạo k-means++, giữ lần có J nhỏ nhất
    max_iter: int = 300        # Số vòng lặp tối đa mỗi lần chạy
    tol: float = 1e-4          # Ngưỡng hội tụ theo tổng bình phương dịch chuyển tâm
    random_seed: int = 42      # Hạt giống ngẫu nhiên đảm bảo tái lập kết quả
    level_threshold: float = 0.5  # Ngưỡng z-score phân mức cao/thấp khi diễn giải
