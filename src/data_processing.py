"""Đọc, kiểm tra chất lượng, mô tả thống kê và tiền xử lý dữ liệu khách hàng."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import (
    COL_GENDER,
    COL_ID,
    DEFAULT_FEATURES,
    NUMERIC_COLS,
)


@dataclass(frozen=True)
class DataSummary:
    """Tóm tắt chất lượng và thống kê mô tả của bộ dữ liệu đầu vào."""

    n_rows: int
    n_cols: int
    missing_values: int
    duplicate_rows: int
    duplicate_ids: int
    gender_counts: dict[str, int]
    numeric_stats: pd.DataFrame
    iqr_outliers: dict[str, int]


def load_data(path: Path) -> pd.DataFrame:
    """Đọc file CSV và kiểm tra đầy đủ cấu trúc cột, kiểu số và tính hợp lệ."""
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file dữ liệu: {path}\n"
            "Hãy đặt Mall_Customers.csv cùng thư mục với file kmeans_phan_nhom.py."
        )

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"File dữ liệu rỗng: {path}")

    required_cols = {COL_ID, COL_GENDER, *NUMERIC_COLS}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"File dữ liệu thiếu cột bắt buộc: {sorted(missing_cols)}")

    # Kiểm tra các cột số không có NaN/inf hoặc chuỗi lỗi định dạng
    for col in NUMERIC_COLS:
        numeric_series = pd.to_numeric(df[col], errors="coerce")
        if numeric_series.isna().any() or not np.all(np.isfinite(numeric_series.to_numpy(dtype=float))):
            raise ValueError(f"Cột số '{col}' chứa giá trị thiếu hoặc không hợp lệ.")
        df[col] = numeric_series

    return df


def count_iqr_outliers(series: pd.Series) -> int:
    """Đếm số giá trị ngoại lai theo quy tắc Tukey 1,5 x IQR."""
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return int(((series < lower) | (series > upper)).sum())


def summarize_data(df: pd.DataFrame) -> DataSummary:
    """Tính toàn bộ chỉ số kiểm tra chất lượng và thống kê mô tả (tách biệt với in ấn)."""
    return DataSummary(
        n_rows=len(df),
        n_cols=df.shape[1],
        missing_values=int(df.isna().sum().sum()),
        duplicate_rows=int(df.duplicated().sum()),
        duplicate_ids=int(df[COL_ID].duplicated().sum()),
        gender_counts=df[COL_GENDER].value_counts().to_dict(),
        numeric_stats=df[list(NUMERIC_COLS)].describe().round(2).T,
        iqr_outliers={col: count_iqr_outliers(df[col]) for col in NUMERIC_COLS},
    )


def describe_data(df: pd.DataFrame) -> DataSummary:
    """In tóm tắt dữ liệu ở Bước 1 và trả về đối tượng DataSummary."""
    summary = summarize_data(df)
    print(f"Số khách hàng: {summary.n_rows}, số thuộc tính: {summary.n_cols}")
    print(f"Số ô bị thiếu giá trị: {summary.missing_values}")
    print(
        f"Số bản ghi trùng lặp: {summary.duplicate_rows}, "
        f"mã khách hàng trùng: {summary.duplicate_ids}"
    )
    print("Phân bố giới tính:", summary.gender_counts)
    print("\nThống kê mô tả các thuộc tính số:")
    print(summary.numeric_stats.to_string())
    print("\nSố giá trị ngoại lai theo quy tắc 1,5 x IQR:", summary.iqr_outliers)
    return summary


def preprocess(
    df: pd.DataFrame,
    features: Sequence[str] = DEFAULT_FEATURES,
) -> tuple[np.ndarray, StandardScaler]:
    """Loại bỏ CustomerID/Gender, trích xuất đặc trưng số và chuẩn hóa z-score.

    Chuẩn hóa z = (x - mean) / std bằng StandardScaler để các đặc trưng có
    cùng thang đo (trung bình 0, độ lệch chuẩn 1) trước khi tính khoảng cách Euclid.
    """
    feature_list = list(features)
    if not feature_list:
        raise ValueError("Danh sách đặc trưng features không được rỗng.")
    missing = [col for col in feature_list if col not in df.columns]
    if missing:
        raise ValueError(f"Không tìm thấy cột đặc trưng trong dữ liệu: {missing}")

    raw_values = df[feature_list].to_numpy(dtype=float)
    if not np.all(np.isfinite(raw_values)):
        raise ValueError("Dữ liệu đặc trưng đầu vào chứa NaN hoặc vô cực.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(raw_values)
    return X_scaled, scaler
