"""Chương trình chính: Áp dụng thuật toán K-Means khảo sát hành vi mua sắm khách hàng.

Dữ liệu:
    Mall Customer Segmentation Data (Kaggle), 200 khách hàng (`Mall_Customers.csv`).

Cách chạy:
    pip install -r requirements.txt
    python kmeans_phan_nhom.py
    python kmeans_phan_nhom.py --predict 85 20   # Dự đoán nhóm cho 1 khách hàng mới

Quy trình thực nghiệm (khớp với báo cáo):
    Bước 1. Đọc, kiểm tra chất lượng và mô tả dữ liệu (EDA)
    Bước 2. Tiền xử lý: chọn đặc trưng và chuẩn hóa StandardScaler
    Bước 3. Khảo sát số cụm K = 2..10 (Elbow, Silhouette, Davies-Bouldin) và đối chứng 2D vs 3D
    Bước 4. Phân cụm với K tối ưu và kiểm chứng với KMeans của scikit-learn
    Bước 5. Diễn giải đặc điểm từng nhóm, gợi ý chiến lược và xuất biểu đồ / bảng CSV
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    COL_INCOME,
    COL_SPENDING,
    DATA_FILE,
    KMeansConfig,
    OUTPUT_DIR,
)
from src.data_processing import describe_data, load_data, preprocess
from src.evaluation import (
    classify_new_customer,
    compare_feature_sets,
    compare_with_sklearn,
    order_clusters,
    profile_clusters,
    survey_k,
)
from src.visualization import (
    plot_clusters,
    plot_distributions,
    plot_elbow_silhouette,
)


def print_section(title: str) -> None:
    """In tiêu đề rõ ràng cho từng bước thực nghiệm."""
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


def _clean_zero(values: np.ndarray, decimals: int = 3) -> np.ndarray:
    """Làm tròn mảng số và khử số 0 âm (-0.0) khi hiển thị ra màn hình."""
    rounded = np.round(values, decimals)
    return np.where(np.isclose(rounded, 0.0), 0.0, rounded)


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh tùy chọn phục vụ chạy lại hoặc demo dự đoán khách hàng mới."""
    parser = argparse.ArgumentParser(
        description="Phân nhóm hành vi mua sắm khách hàng bằng thuật toán K-Means tự cài đặt."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_FILE,
        help="Đường dẫn tới file CSV dữ liệu khách hàng (mặc định: Mall_Customers.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR,
        help="Thư mục lưu biểu đồ PNG và bảng kết quả CSV (mặc định: ket_qua/).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Cố định số cụm K muốn phân cụm (nếu bỏ trống sẽ tự chọn K có Silhouette lớn nhất).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Hạt giống ngẫu nhiên để tái lập kết quả (mặc định: 42).",
    )
    parser.add_argument(
        "--predict",
        nargs=2,
        type=float,
        metavar=("THU_NHAP_KUSD", "DIEM_CHI_TIEU"),
        default=None,
        help="Dự đoán nhóm cho một khách hàng mới theo (Thu nhập k$, Điểm chi tiêu 1-100).",
    )
    return parser.parse_args()


def run_pipeline(
    data_path: Path,
    output_dir: Path,
    config: KMeansConfig,
    forced_k: int | None = None,
    new_customer: tuple[float, float] | None = None,
) -> None:
    """Thực thi trọn vẹn quy trình 5 bước và lưu toàn bộ kết quả vào output_dir."""
    if COL_INCOME not in config.features or COL_SPENDING not in config.features:
        raise ValueError("config.features phải chứa Thu nhập và Điểm chi tiêu để vẽ và diễn giải.")

    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 12)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Bước 1: Đọc và mô tả dữ liệu
    # ------------------------------------------------------------------
    print_section("1. MÔ TẢ VÀ KIỂM TRA CHẤT LƯỢNG DỮ LIỆU")
    df = load_data(data_path)
    describe_data(df)
    plot_distributions(df, output_dir / "hinh_1_phan_bo_du_lieu.png")

    # ------------------------------------------------------------------
    # Bước 2: Tiền xử lý và chuẩn hóa đặc trưng
    # ------------------------------------------------------------------
    print_section("2. TIỀN XỬ LÝ VÀ CHUẨN HÓA ĐẶC TRƯNG")
    X, scaler = preprocess(df, features=config.features)
    mean_clean = _clean_zero(X.mean(axis=0))
    std_clean = _clean_zero(X.std(axis=0))
    print(f"Đặc trưng đưa vào phân cụm: {list(config.features)}")
    print(
        f"Ma trận sau chuẩn hóa: {X.shape[0]} x {X.shape[1]}, "
        f"trung bình = {mean_clean}, độ lệch chuẩn = {std_clean}"
    )

    # ------------------------------------------------------------------
    # Bước 3: Khảo sát số cụm K (Elbow, Silhouette, Davies-Bouldin) & đối chứng 2D vs 3D
    # ------------------------------------------------------------------
    print_section("3. KHẢO SÁT SỐ CỤM K (ELBOW, SILHOUETTE, DAVIES-BOULDIN)")
    survey = survey_k(X, config)
    print(survey.table.to_string(index=False))

    chosen_k = forced_k if forced_k is not None else survey.best_k
    if chosen_k not in survey.results_by_k:
        raise ValueError(
            f"Giá trị --k={chosen_k} nằm ngoài khoảng khảo sát {list(config.k_range)}."
        )

    survey.table.to_csv(output_dir / "khao_sat_k.csv", index=False, encoding="utf-8-sig")
    plot_elbow_silhouette(survey.table, chosen_k, output_dir / "hinh_2_elbow_silhouette.png")
    print(
        f"=> Chọn K = {chosen_k} "
        f"(Silhouette = {survey.table.loc[survey.table['K'] == chosen_k, 'Silhouette'].iloc[0]:.4f}, "
        f"đối chiếu điểm khuỷu trên đồ thị Elbow)."
    )

    print("\nĐối chứng phương án 2 đặc trưng vs 3 đặc trưng (+ Tuổi):")
    feature_comparison = compare_feature_sets(df, config)
    print(feature_comparison.to_string(index=False))
    feature_comparison.to_csv(
        output_dir / "so_sanh_2d_va_3d.csv", index=False, encoding="utf-8-sig"
    )

    # ------------------------------------------------------------------
    # Bước 4: Phân cụm với K đã chọn và kiểm chứng với scikit-learn
    # ------------------------------------------------------------------
    print_section(f"4. PHÂN CỤM VỚI K = {chosen_k} VÀ KIỂM CHỨNG SCIKIT-LEARN")
    raw_result = survey.results_by_k[chosen_k]
    ordered_result = order_clusters(
        raw_result,
        scaler.inverse_transform(raw_result.centers),
        df,
        features=config.features,
        threshold=config.level_threshold,
    )
    status = "đã hội tụ" if ordered_result.converged else "đạt giới hạn vòng lặp tối đa"
    print(f"K-Means tự cài đặt {status} sau {ordered_result.n_iter} vòng lặp, J = {ordered_result.inertia:.4f}")

    validation = compare_with_sklearn(X, ordered_result, config)
    print(
        f"WCSS tự cài đặt: {validation.custom_inertia:.4f} | "
        f"WCSS scikit-learn: {validation.sklearn_inertia:.4f} "
        f"(chênh lệch: {validation.inertia_abs_diff:.6f})"
    )
    print(
        f"Chỉ số Adjusted Rand (ARI) giữa hai cách cài đặt: "
        f"{validation.adjusted_rand_index:.4f} (1.0000 là trùng khớp hoàn toàn)"
    )

    # ------------------------------------------------------------------
    # Bước 5: Diễn giải đặc điểm từng nhóm, gợi ý chiến lược và xuất kết quả
    # ------------------------------------------------------------------
    print_section("5. ĐẶC ĐIỂM CÁC NHÓM KHÁCH HÀNG VÀ GỢI Ý CHIẾN LƯỢC")
    centers_original = scaler.inverse_transform(ordered_result.centers)
    data_labeled, profile = profile_clusters(
        df, ordered_result.labels, threshold=config.level_threshold
    )
    print(profile.to_string())

    data_labeled.to_csv(
        output_dir / "khach_hang_da_phan_nhom.csv", index=False, encoding="utf-8-sig"
    )
    profile.to_csv(output_dir / "dac_diem_nhom.csv", encoding="utf-8-sig")
    plot_clusters(
        data_labeled,
        profile,
        centers_original,
        output_dir / "hinh_3_ket_qua_phan_cum.png",
        features=config.features,
    )
    print(f"\nĐã lưu đầy đủ biểu đồ PNG và bảng kết quả CSV vào: {output_dir}")

    # ------------------------------------------------------------------
    # Tùy chọn: Dự đoán nhóm cho một khách hàng mới
    # ------------------------------------------------------------------
    if new_customer is not None:
        income, spending = new_customer
        print_section("6. PHÂN NHÓM KHÁCH HÀNG MỚI")
        prediction = classify_new_customer(
            income=income,
            spending=spending,
            scaler=scaler,
            centers_scaled=ordered_result.centers,
            profile=profile,
        )
        print(f"Khách hàng đầu vào: Thu nhập = {income} k$, Điểm chi tiêu = {spending}")
        print(f"=> Thuộc Nhóm {prediction['nhom']} ({prediction['ten_nhom']})")
        print(f"   Đặc điểm: {prediction['dac_diem']}")
        print(f"   Chiến lược đề xuất: {prediction['chien_luoc']}")
        print(f"   Khoảng cách Euclid đến tâm cụm (không gian chuẩn hóa): {prediction['khoang_cach_den_tam_chuan_hoa']}")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    args = parse_args()
    config = KMeansConfig(random_seed=args.seed)
    try:
        run_pipeline(
            data_path=args.data,
            output_dir=args.output,
            config=config,
            forced_k=args.k,
            new_customer=tuple(args.predict) if args.predict else None,
        )
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(f"Lỗi thực thi: {exc}")


if __name__ == "__main__":
    main()
