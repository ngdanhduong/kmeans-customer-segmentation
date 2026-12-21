"""Khảo sát số cụm K, kiểm chứng mô hình, diễn giải nhóm và dự đoán khách hàng mới."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from src.config import (
    COL_AGE,
    COL_GENDER,
    COL_ID,
    COL_INCOME,
    COL_SPENDING,
    DEFAULT_FEATURES,
    EXTENDED_FEATURES_3D,
    KMeansConfig,
    LEVEL_RANK,
    SEGMENT_PROFILES,
)
from src.data_processing import preprocess
from src.kmeans_core import KMeansResult, kmeans, predict_clusters


@dataclass(frozen=True)
class KSurveyOutput:
    """Kết quả khảo sát số cụm K kèm bộ mô hình đã huấn luyện để tái sử dụng."""

    table: pd.DataFrame
    results_by_k: dict[int, KMeansResult]
    best_k: int


@dataclass(frozen=True)
class SklearnValidation:
    """Kết quả đối chiếu K-Means tự cài đặt với scikit-learn."""

    custom_inertia: float
    sklearn_inertia: float
    inertia_abs_diff: float
    adjusted_rand_index: float


def survey_k(X: np.ndarray, config: KMeansConfig) -> KSurveyOutput:
    """Khảo sát K trên config.k_range theo WCSS (Elbow), Silhouette và Davies-Bouldin."""
    rows: list[dict[str, float | int]] = []
    results_by_k: dict[int, KMeansResult] = {}

    for k in config.k_range:
        result = kmeans(
            X,
            k=k,
            n_init=config.n_init,
            max_iter=config.max_iter,
            tol=config.tol,
            seed=config.random_seed,
        )
        results_by_k[k] = result

        n_unique = len(np.unique(result.labels))
        if n_unique >= 2:
            sil = float(silhouette_score(X, result.labels))
            dbi = float(davies_bouldin_score(X, result.labels))
        else:
            sil = float("nan")
            dbi = float("nan")

        rows.append(
            {
                "K": k,
                "WCSS": round(result.inertia, 2),
                "Silhouette": round(sil, 4),
                "Davies_Bouldin": round(dbi, 4),
            }
        )

    table = pd.DataFrame(rows)
    best_k = int(table.loc[table["Silhouette"].idxmax(), "K"])
    return KSurveyOutput(table=table, results_by_k=results_by_k, best_k=best_k)


def compare_feature_sets(df: pd.DataFrame, config: KMeansConfig) -> pd.DataFrame:
    """Đối chứng thực nghiệm phương án 2 đặc trưng (Thu nhập, Chi tiêu) với 3 đặc trưng (+ Tuổi)."""
    feature_variants = [
        ("2 đặc trưng (Thu nhập, Chi tiêu)", DEFAULT_FEATURES),
        ("3 đặc trưng (Tuổi, Thu nhập, Chi tiêu)", EXTENDED_FEATURES_3D),
    ]
    rows: list[dict[str, object]] = []
    for label, feats in feature_variants:
        X_variant, _ = preprocess(df, features=feats)
        survey = survey_k(X_variant, config)
        best_row = survey.table.loc[survey.table["K"] == survey.best_k].iloc[0]
        rows.append(
            {
                "phuong_an": label,
                "so_dac_trung": len(feats),
                "k_toi_uu": int(best_row["K"]),
                "WCSS": float(best_row["WCSS"]),
                "Silhouette_max": float(best_row["Silhouette"]),
                "Davies_Bouldin": float(best_row["Davies_Bouldin"]),
            }
        )
    return pd.DataFrame(rows)


def compare_with_sklearn(
    X: np.ndarray,
    result: KMeansResult,
    config: KMeansConfig,
) -> SklearnValidation:
    """Đối chiếu WCSS và độ trùng khớp phân cụm (ARI) với KMeans của scikit-learn."""
    sk_model = SklearnKMeans(
        n_clusters=len(result.centers),
        init="k-means++",
        n_init=config.n_init,
        max_iter=config.max_iter,
        tol=config.tol,
        random_state=config.random_seed,
    ).fit(X)

    ari = float(adjusted_rand_score(result.labels, sk_model.labels_))
    sk_inertia = float(sk_model.inertia_)
    return SklearnValidation(
        custom_inertia=result.inertia,
        sklearn_inertia=sk_inertia,
        inertia_abs_diff=abs(result.inertia - sk_inertia),
        adjusted_rand_index=ari,
    )


def level_of(value: float, column: pd.Series, threshold: float = 0.5) -> str:
    """Phân mức 'thấp' / 'trung bình' / 'cao' dựa trên z-score (ddof=0 giống StandardScaler)."""
    std = float(column.std(ddof=0))
    if std == 0.0:
        return "trung bình"
    z = (float(value) - float(column.mean())) / std
    if z > threshold:
        return "cao"
    if z < -threshold:
        return "thấp"
    return "trung bình"


def order_clusters(
    result: KMeansResult,
    centers_original: np.ndarray,
    df: pd.DataFrame,
    features: Sequence[str] = DEFAULT_FEATURES,
    threshold: float = 0.5,
) -> KMeansResult:
    """Đánh số lại các cụm theo mức thu nhập tăng dần rồi điểm chi tiêu tăng dần."""
    feature_list = list(features)
    income_idx = feature_list.index(COL_INCOME)
    spending_idx = feature_list.index(COL_SPENDING)

    income = centers_original[:, income_idx]
    spending = centers_original[:, spending_idx]
    income_rank = [LEVEL_RANK[level_of(v, df[COL_INCOME], threshold)] for v in income]

    order = np.lexsort((spending, income_rank))
    new_label = np.empty_like(order)
    new_label[order] = np.arange(len(order))

    return KMeansResult(
        centers=result.centers[order],
        labels=new_label[result.labels],
        inertia=result.inertia,
        n_iter=result.n_iter,
        converged=result.converged,
    )


def profile_clusters(
    df: pd.DataFrame,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tổng hợp đặc điểm nhân khẩu học, đặt tên nhóm và gợi ý chiến lược cho từng cụm."""
    data = df.assign(Nhom=labels + 1)
    total_customers = len(data)

    raw_profile = data.groupby("Nhom").agg(
        so_khach_hang=(COL_ID, "count"),
        tuoi_tb=(COL_AGE, "mean"),
        thu_nhap_tb=(COL_INCOME, "mean"),
        chi_tieu_tb=(COL_SPENDING, "mean"),
        ti_le_nu_pct=(COL_GENDER, lambda g: (g == "Female").mean() * 100.0),
    )

    # Tính mức cao/thấp trên giá trị trung bình CHƯA làm tròn để nhất quán với order_clusters
    levels = [
        (
            level_of(row.thu_nhap_tb, df[COL_INCOME], threshold),
            level_of(row.chi_tieu_tb, df[COL_SPENDING], threshold),
        )
        for row in raw_profile.itertuples()
    ]
    descriptions = [f"Thu nhập {inc}, chi tiêu {sp}" for inc, sp in levels]
    names = [
        SEGMENT_PROFILES.get(lv, (desc, "Cần khảo sát thêm hành vi nhóm"))[0]
        for lv, desc in zip(levels, descriptions)
    ]
    strategies = [
        SEGMENT_PROFILES.get(lv, (desc, "Cần khảo sát thêm hành vi nhóm"))[1]
        for lv, desc in zip(levels, descriptions)
    ]

    profile = raw_profile.assign(
        ti_le_kh_pct=(raw_profile["so_khach_hang"] / total_customers) * 100.0,
    ).round(1)
    # Đặt thứ tự cột rõ ràng: số lượng, tỉ lệ %, tuổi, thu nhập, chi tiêu, tỉ lệ nữ, diễn giải
    profile = profile[
        [
            "so_khach_hang",
            "ti_le_kh_pct",
            "tuoi_tb",
            "thu_nhap_tb",
            "chi_tieu_tb",
            "ti_le_nu_pct",
        ]
    ].assign(
        dac_diem=descriptions,
        ten_nhom=names,
        chien_luoc=strategies,
    )
    return data, profile


def classify_new_customer(
    income: float,
    spending: float,
    scaler: StandardScaler,
    centers_scaled: np.ndarray,
    profile: pd.DataFrame,
) -> dict[str, object]:
    """Xác định nhóm khách hàng phù hợp cho một khách hàng mới dựa trên tâm cụm đã học."""
    sample_raw = np.array([[float(income), float(spending)]], dtype=float)
    sample_scaled = scaler.transform(sample_raw)
    cluster_idx = int(predict_clusters(sample_scaled, centers_scaled)[0])
    cluster_id = cluster_idx + 1

    dist_scaled = float(np.linalg.norm(sample_scaled[0] - centers_scaled[cluster_idx]))
    row = profile.loc[cluster_id]
    return {
        "nhom": cluster_id,
        "ten_nhom": str(row["ten_nhom"]),
        "dac_diem": str(row["dac_diem"]),
        "chien_luoc": str(row["chien_luoc"]),
        "khoang_cach_den_tam_chuan_hoa": round(dist_scaled, 4),
    }
