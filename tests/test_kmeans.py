"""Bộ kiểm thử đơn vị xác minh tính đúng đắn toán học của thuật toán K-Means tự cài đặt."""

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from src.config import COL_AGE, COL_GENDER, COL_ID, COL_INCOME, COL_SPENDING
from src.evaluation import classify_new_customer, profile_clusters
from src.kmeans_core import (
    assign_clusters,
    compute_inertia,
    init_kmeans_plus_plus,
    kmeans,
    kmeans_single_run,
    predict_clusters,
    squared_distances,
    update_centers,
)


class TestKMeansCore(unittest.TestCase):
    """Kiểm thử các thành phần toán học lõi trong src/kmeans_core.py."""

    def test_squared_distances_exact(self) -> None:
        X = np.array([[0.0, 0.0], [3.0, 4.0]])
        centers = np.array([[0.0, 0.0], [3.0, 0.0]])
        d2 = squared_distances(X, centers)
        expected = np.array([[0.0, 9.0], [25.0, 16.0]])
        np.testing.assert_allclose(d2, expected)

    def test_kmeans_plus_plus_handles_all_identical_points(self) -> None:
        X = np.ones((10, 2), dtype=float)
        rng = np.random.default_rng(42)
        centers = init_kmeans_plus_plus(X, k=3, rng=rng)
        self.assertEqual(centers.shape, (3, 2))
        self.assertTrue(np.all(np.isfinite(centers)))

    def test_update_centers_relocates_empty_cluster(self) -> None:
        X = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]])
        old_centers = np.array([[0.5, 0.0], [50.0, 0.0]])
        labels = np.array([0, 0, 0])  # Cụm 1 bị rỗng hoàn toàn
        new_centers = update_centers(X, labels, old_centers)
        np.testing.assert_allclose(new_centers[0], [11.0 / 3.0, 0.0])
        # Điểm xa tâm cũ nhất là [10.0, 0.0] được dùng làm tâm mới cho cụm rỗng
        np.testing.assert_allclose(new_centers[1], [10.0, 0.0])

    def test_labels_centers_inertia_consistency_when_stopped_early(self) -> None:
        rng = np.random.default_rng(7)
        X = np.vstack([rng.normal(0, 1, (30, 2)), rng.normal(5, 1, (30, 2))])
        result = kmeans_single_run(X, k=2, rng=np.random.default_rng(1), max_iter=1, tol=1e-9)
        reassigned = assign_clusters(X, result.centers)
        np.testing.assert_array_equal(result.labels, reassigned)
        self.assertAlmostEqual(
            result.inertia,
            compute_inertia(X, result.labels, result.centers),
            places=10,
        )

    def test_kmeans_recovers_separated_clusters_deterministically(self) -> None:
        rng = np.random.default_rng(123)
        c1 = rng.normal([0.0, 0.0], 0.25, size=(40, 2))
        c2 = rng.normal([8.0, 0.0], 0.25, size=(40, 2))
        c3 = rng.normal([4.0, 8.0], 0.25, size=(40, 2))
        X = np.vstack([c1, c2, c3])
        true_labels = np.array([0] * 40 + [1] * 40 + [2] * 40)

        res_a = kmeans(X, k=3, n_init=5, seed=42)
        res_b = kmeans(X, k=3, n_init=5, seed=42)

        self.assertAlmostEqual(adjusted_rand_score(true_labels, res_a.labels), 1.0, places=6)
        self.assertTrue(res_a.converged)
        np.testing.assert_array_equal(res_a.labels, res_b.labels)
        np.testing.assert_allclose(res_a.centers, res_b.centers)

    def test_validation_rejects_bad_inputs(self) -> None:
        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        with self.assertRaises(ValueError):
            kmeans(X, k=0)
        with self.assertRaises(ValueError):
            kmeans(X, k=3)
        with self.assertRaises(ValueError):
            kmeans(np.array([[1.0, np.nan], [3.0, 4.0]]), k=1)
        with self.assertRaises(ValueError):
            predict_clusters(np.array([[1.0, 2.0, 3.0]]), centers=X)


class TestCustomerEvaluation(unittest.TestCase):
    """Kiểm thử diễn giải nhóm và dự đoán khách hàng mới."""

    def test_profile_and_classify_new_customer(self) -> None:
        df = pd.DataFrame(
            {
                COL_ID: [1, 2, 3, 4],
                COL_GENDER: ["Female", "Male", "Female", "Male"],
                COL_AGE: [40, 42, 30, 32],
                COL_INCOME: [20.0, 22.0, 90.0, 92.0],
                COL_SPENDING: [15.0, 17.0, 85.0, 87.0],
            }
        )
        scaler = StandardScaler()
        X = scaler.fit_transform(df[[COL_INCOME, COL_SPENDING]].to_numpy(float))
        labels = np.array([0, 0, 1, 1])
        centers = np.vstack([X[:2].mean(axis=0), X[2:].mean(axis=0)])

        _, profile = profile_clusters(df, labels, threshold=0.5)
        self.assertEqual(profile.loc[1, "ten_nhom"], "Thận trọng")
        self.assertEqual(profile.loc[2, "ten_nhom"], "Cao cấp")

        pred = classify_new_customer(95.0, 90.0, scaler, centers, profile)
        self.assertEqual(pred["nhom"], 2)
        self.assertEqual(pred["ten_nhom"], "Cao cấp")


if __name__ == "__main__":
    unittest.main()
