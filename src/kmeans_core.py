"""Cài đặt thuật toán K-Means thuần NumPy theo đúng quy trình 4 bước lý thuyết.

Các bước thuật toán:
    1. Khởi tạo K tâm cụm bằng k-means++ (init_kmeans_plus_plus)
    2. Gán mỗi điểm vào cụm có tâm gần nhất theo khoảng cách Euclid (assign_clusters)
    3. Cập nhật tâm cụm bằng trung bình cộng các điểm trong cụm (update_centers)
    4. Lặp bước 2 và 3 đến khi tổng bình phương dịch chuyển tâm <= tol hoặc hết max_iter
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KMeansResult:
    """Kết quả sau khi hội tụ của thuật toán K-Means."""

    centers: np.ndarray  # Ma trận (K, d): tọa độ K tâm cụm
    labels: np.ndarray   # Vector (n,): nhãn cụm 0..K-1 đồng bộ với centers
    inertia: float       # Hàm mục tiêu J (WCSS): tổng bình phương khoảng cách đến tâm
    n_iter: int          # Số vòng lặp đã thực hiện
    converged: bool      # True nếu đạt ngưỡng dịch chuyển <= tol trước max_iter


def _validate_inputs(X: np.ndarray, k: int) -> np.ndarray:
    """Kiểm tra tính hợp lệ của ma trận dữ liệu đầu vào và số cụm K."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Ma trận X phải có 2 chiều (n, d), nhận được {arr.ndim} chiều.")
    n_samples, n_features = arr.shape
    if n_samples == 0 or n_features == 0:
        raise ValueError("Ma trận X không được rỗng.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Ma trận X chứa giá trị NaN hoặc vô cực (inf).")
    if not isinstance(k, (int, np.integer)) or k < 1 or k > n_samples:
        raise ValueError(f"Số cụm K phải nằm trong [1, {n_samples}], nhận được K={k}.")
    return arr


def squared_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Tính ma trận (n, K) bình phương khoảng cách Euclid từ mỗi điểm đến mỗi tâm."""
    diff = X[:, np.newaxis, :] - centers[np.newaxis, :, :]
    return np.sum(diff * diff, axis=2)


def init_kmeans_plus_plus(
    X: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Bước 1. Khởi tạo K tâm cụm bằng thuật toán k-means++ (Arthur & Vassilvitskii, 2007).

    Tâm đầu tiên chọn đều ngẫu nhiên; mỗi tâm tiếp theo được chọn với xác suất
    tỉ lệ thuận với bình phương khoảng cách đến tâm gần nhất đã chọn.
    """
    n_samples = len(X)
    centers = [X[int(rng.integers(n_samples))]]

    for _ in range(1, k):
        nearest_d2 = squared_distances(X, np.asarray(centers)).min(axis=1)
        total_d2 = float(nearest_d2.sum())
        if total_d2 <= 0.0:
            # Phòng trường hợp mọi điểm còn lại đều trùng hoàn toàn với tâm đã chọn
            next_idx = int(rng.integers(n_samples))
        else:
            probs = nearest_d2 / total_d2
            next_idx = int(rng.choice(n_samples, p=probs))
        centers.append(X[next_idx])

    return np.asarray(centers, dtype=float)


def assign_clusters(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Bước 2. Gán mỗi điểm dữ liệu vào cụm có tâm gần nhất (Euclid)."""
    return squared_distances(X, centers).argmin(axis=1)


def update_centers(
    X: np.ndarray,
    labels: np.ndarray,
    old_centers: np.ndarray,
) -> np.ndarray:
    """Bước 3. Cập nhật tâm cụm bằng trung bình các điểm thuộc cụm đó.

    Nếu một cụm bị rỗng, đặt lại tâm cụm về điểm có khoảng cách bình phương lớn
    nhất tới tâm hiện tại của nó để tránh cụm chết và tiếp tục giảm WCSS.
    """
    k = len(old_centers)
    new_centers = np.empty_like(old_centers, dtype=float)
    empty_clusters: list[int] = []

    for j in range(k):
        mask = labels == j
        if np.any(mask):
            new_centers[j] = X[mask].mean(axis=0)
        else:
            empty_clusters.append(j)

    if empty_clusters:
        point_d2 = np.sum((X - old_centers[labels]) ** 2, axis=1)
        farthest_order = np.argsort(point_d2)[::-1]
        for idx, j in enumerate(empty_clusters):
            new_centers[j] = X[farthest_order[idx % len(X)]]

    return new_centers


def compute_inertia(
    X: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
) -> float:
    """Tính hàm mục tiêu J (WCSS): tổng bình phương khoảng cách từ điểm đến tâm cụm."""
    diff = X - centers[labels]
    return float(np.sum(diff * diff))


def kmeans_single_run(
    X: np.ndarray,
    k: int,
    rng: np.random.Generator,
    max_iter: int = 300,
    tol: float = 1e-4,
) -> KMeansResult:
    """Chạy một lượt K-Means đầy đủ từ một bộ tâm khởi tạo k-means++."""
    centers = init_kmeans_plus_plus(X, k, rng)
    converged = False
    n_iter = 0

    for n_iter in range(1, max_iter + 1):
        labels = assign_clusters(X, centers)
        new_centers = update_centers(X, labels, centers)
        shift = float(np.sum((new_centers - centers) ** 2))
        centers = new_centers
        if shift <= tol:  # Bước 4. Dừng khi tổng dịch chuyển bình phương <= tol
            converged = True
            break

    # Đồng bộ lại nhãn theo tâm cuối cùng để (centers, labels, inertia) luôn nhất quán
    final_labels = assign_clusters(X, centers)
    inertia = compute_inertia(X, final_labels, centers)
    return KMeansResult(
        centers=centers,
        labels=final_labels,
        inertia=inertia,
        n_iter=n_iter,
        converged=converged,
    )


def kmeans(
    X: np.ndarray,
    k: int,
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    seed: int = 42,
) -> KMeansResult:
    """Chạy K-Means nhiều lần (n_init) và chọn kết quả có WCSS (J) nhỏ nhất.

    Vì K-Means chỉ đảm bảo hội tụ về cực tiểu cục bộ, chạy nhiều khởi tạo khác
    nhau giúp hạn chế rơi vào nghiệm cục bộ kém.
    """
    arr = _validate_inputs(X, k)
    if n_init < 1:
        raise ValueError(f"n_init phải >= 1, nhận được {n_init}.")
    if max_iter < 1:
        raise ValueError(f"max_iter phải >= 1, nhận được {max_iter}.")
    if tol < 0.0:
        raise ValueError(f"tol phải >= 0, nhận được {tol}.")

    rng = np.random.default_rng(seed)
    runs = [
        kmeans_single_run(arr, int(k), rng, max_iter=max_iter, tol=tol)
        for _ in range(n_init)
    ]
    return min(runs, key=lambda run: run.inertia)


def predict_clusters(X_new: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Dự đoán nhãn cụm (0..K-1) cho các điểm dữ liệu mới (đã chuẩn hóa cùng thang đo)."""
    arr = np.asarray(X_new, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError("Dữ liệu dự đoán phải có 1 hoặc 2 chiều.")
    if arr.shape[1] != centers.shape[1]:
        raise ValueError(
            f"Số đặc trưng không khớp: mô hình cần {centers.shape[1]}, nhận được {arr.shape[1]}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Dữ liệu dự đoán chứa giá trị NaN hoặc vô cực.")
    return assign_clusters(arr, centers)
