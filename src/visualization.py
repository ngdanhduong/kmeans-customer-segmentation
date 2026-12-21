"""Vẽ các biểu đồ chuẩn học thuật cho báo cáo phân nhóm khách hàng bằng K-Means."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Lưu ảnh ra file không cần giao diện cửa sổ
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patheffects  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import (
    COL_AGE,
    COL_INCOME,
    COL_SPENDING,
    COLORS,
    DEFAULT_FEATURES,
    GRID,
    INK,
    INK_MUTED,
    MARKERS,
    NUMERIC_COLS,
)


def style_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Áp dụng phong cách tối giản, dễ đọc cho các trục tọa độ."""
    ax.set_title(title, color=INK, fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel(xlabel, color=INK_MUTED, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_MUTED, fontsize=10)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED)


def plot_distributions(df: pd.DataFrame, path: Path) -> None:
    """Hình 1. Phân bố tuổi, thu nhập hằng năm và điểm chi tiêu kèm đường trung bình."""
    labels = {
        COL_AGE: ("Phân bố tuổi", "Tuổi"),
        COL_INCOME: ("Phân bố thu nhập", "Thu nhập hằng năm (nghìn USD)"),
        COL_SPENDING: ("Phân bố điểm chi tiêu", "Điểm chi tiêu (1-100)"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for ax, col in zip(axes, NUMERIC_COLS):
        series = df[col]
        mean_val = float(series.mean())
        ax.hist(series, bins=15, color=COLORS[0], edgecolor="white", linewidth=1.3, alpha=0.92)
        ax.axvline(mean_val, color=COLORS[1], linestyle="--", linewidth=1.6, label=f"TB = {mean_val:.2f}")
        title, xlabel = labels[col]
        style_axes(ax, title, xlabel, "Số khách hàng")
        ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_elbow_silhouette(table: pd.DataFrame, best_k: int, path: Path) -> None:
    """Hình 2. Đồ thị Elbow (WCSS) và hệ số Silhouette theo số cụm K."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    panels = [
        (ax1, "WCSS", "Phương pháp Elbow", "WCSS (J)", "WCSS"),
        (ax2, "Silhouette", "Hệ số Silhouette trung bình", "Silhouette", "Sil"),
    ]
    for ax, col, title, ylabel, short_name in panels:
        ax.plot(
            table["K"],
            table[col],
            color=COLORS[0],
            linewidth=2.0,
            marker="o",
            markersize=7,
        )
        best_value = float(table.loc[table["K"] == best_k, col].iloc[0])
        ax.axvline(best_k, color=INK_MUTED, linestyle=":", linewidth=1.2, alpha=0.8)
        ax.scatter(
            [best_k],
            [best_value],
            s=170,
            facecolors="none",
            edgecolors=COLORS[1],
            linewidths=2.0,
            zorder=4,
        )
        val_fmt = f"{best_value:.2f}" if col == "WCSS" else f"{best_value:.4f}"
        ax.annotate(
            f"K = {best_k}\n({short_name} = {val_fmt})",
            (best_k, best_value),
            textcoords="offset points",
            xytext=(12, 8),
            color=INK,
            fontsize=9.5,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": GRID, "alpha": 0.9},
        )
        ax.set_xticks(list(table["K"]))
        ax.margins(y=0.18)
        style_axes(ax, title, "Số cụm K", ylabel)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_clusters(
    data: pd.DataFrame,
    profile: pd.DataFrame,
    centers_original: np.ndarray,
    path: Path,
    features: Sequence[str] = DEFAULT_FEATURES,
) -> None:
    """Hình 3. Phân cụm khách hàng trên mặt phẳng (Thu nhập, Điểm chi tiêu) kèm tâm cụm."""
    fig, ax = plt.subplots(figsize=(9.0, 6.4))
    feature_list = list(features)
    ix = feature_list.index(COL_INCOME)
    iy = feature_list.index(COL_SPENDING)

    for row in profile.itertuples():
        cluster_id = int(row.Index)
        i = cluster_id - 1
        members = data[data["Nhom"] == cluster_id]
        ax.scatter(
            members[COL_INCOME],
            members[COL_SPENDING],
            color=COLORS[i % len(COLORS)],
            marker=MARKERS[i % len(MARKERS)],
            s=48,
            edgecolors="white",
            linewidths=0.8,
            alpha=0.92,
            label=f"Nhóm {cluster_id}: {row.ten_nhom} ({row.so_khach_hang} KH, {row.ti_le_kh_pct:.1f}%)",
        )
        cx, cy = float(centers_original[i, ix]), float(centers_original[i, iy])
        ax.scatter([cx], [cy], marker="X", s=230, color=INK, edgecolors="white", linewidths=1.2, zorder=4)
        ax.annotate(
            f"Nhóm {cluster_id}: {row.ten_nhom}",
            (cx, cy),
            textcoords="offset points",
            xytext=(0, 14),
            ha="center",
            color=INK,
            fontsize=9.5,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": GRID, "alpha": 0.88},
            path_effects=[patheffects.withStroke(linewidth=2, foreground="white")],
            zorder=5,
        )

    style_axes(
        ax,
        "Kết quả phân cụm K-Means (dấu X là tâm cụm)",
        "Thu nhập hằng năm (nghìn USD)",
        "Điểm chi tiêu (1-100)",
    )
    ax.margins(x=0.06, y=0.10)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
