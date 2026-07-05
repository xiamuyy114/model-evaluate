"""Plot graphical-abstract heatmaps for average L4 robustness drop."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_ROOT = ROOT / "results" / "summaries"
OUT_DIR = ROOT / "results" / "figures" / "graphical_abstract"
OUT_BOUNDARY_CSV = OUT_DIR / "boundary_l4_drop_heatmap_values.csv"
OUT_BOUNDARY_PNG = OUT_DIR / "boundary_l4_drop_heatmap.png"
OUT_BOUNDARY_SVG = OUT_DIR / "boundary_l4_drop_heatmap.svg"
OUT_INTERIOR_CSV = OUT_DIR / "interior_l4_drop_heatmap_values.csv"
OUT_INTERIOR_PNG = OUT_DIR / "interior_l4_drop_heatmap.png"
OUT_INTERIOR_SVG = OUT_DIR / "interior_l4_drop_heatmap.svg"
OUT_DUAL_PNG = OUT_DIR / "dual_l4_drop_heatmap.png"
OUT_DUAL_SVG = OUT_DIR / "dual_l4_drop_heatmap.svg"

CONFIGS = [
    ("316L", "dim1_316l_preprocess"),
    ("316L", "dim2_316l_architecture"),
    ("Ti alloy", "dim1_tio_preprocess"),
    ("Ti alloy", "dim2_tio_architecture"),
]
DEGRADATION_ORDER = [
    ("gaussian", "Gaussian"),
    ("salt_pepper", "S&P"),
    ("poisson", "Poisson"),
    ("blur", "Blur"),
    ("brightness_contrast", "B/C"),
]
DATASET_ORDER = ["316L", "Ti alloy"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def compute_heatmap_values(metric_key: str) -> tuple[np.ndarray, list[dict[str, str | float]]]:
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    rows_out: list[dict[str, str | float]] = []

    for dataset_label, task in CONFIGS:
        clean_rows = read_csv(SUMMARY_ROOT / task / "clean_summary.csv")
        degraded_rows = read_csv(SUMMARY_ROOT / task / "degraded_summary.csv")
        clean_map = {
            (row["architecture"], row["preprocess"], row["seed"]): float(row[metric_key])
            for row in clean_rows
        }
        for row in degraded_rows:
            if not row["level"].endswith("_l4"):
                continue
            key = (row["architecture"], row["preprocess"], row["seed"])
            clean_value = clean_map[key]
            degraded_value = float(row[metric_key])
            drop_pct = (clean_value - degraded_value) / clean_value * 100.0 if clean_value else 0.0
            degradation = row["degradation"]
            values[dataset_label][degradation].append(drop_pct)

    heatmap = np.zeros((len(DATASET_ORDER), len(DEGRADATION_ORDER)), dtype=float)
    for i, dataset in enumerate(DATASET_ORDER):
        for j, (degradation_key, _) in enumerate(DEGRADATION_ORDER):
            mean_drop = float(np.mean(values[dataset][degradation_key]))
            heatmap[i, j] = mean_drop
            rows_out.append(
                {
                    "dataset": dataset,
                    "degradation": degradation_key,
                    "avg_drop_pct": round(mean_drop, 4),
                }
            )
    return heatmap, rows_out


def write_csv(rows: list[dict[str, str | float]], out_csv: Path) -> None:
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "degradation", "avg_drop_pct"])
        writer.writeheader()
        writer.writerows(rows)


def draw_heatmap(ax: plt.Axes, data: np.ndarray, title: str, vmax: float):
    image = ax.imshow(data, cmap="YlOrRd", vmin=0, vmax=vmax)
    ax.set_xticks(range(len(DEGRADATION_ORDER)))
    ax.set_xticklabels([label for _, label in DEGRADATION_ORDER])
    ax.set_yticks(range(len(DATASET_ORDER)))
    ax.set_yticklabels(DATASET_ORDER)
    ax.set_title(title)
    ax.set_xlabel("Degradation Type")

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            display_value = 0.0 if abs(value) < 0.05 else value
            text_color = "white" if value >= 55 else "black"
            ax.text(
                j,
                i,
                f"{display_value:.1f}%",
                ha="center",
                va="center",
                color=text_color,
                fontsize=12,
                fontweight="bold",
            )

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, data.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, data.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    return image


def plot_single_heatmap(data: np.ndarray, title: str, colorbar_label: str, out_png: Path, out_svg: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 16,
            "axes.labelsize": 12,
            "figure.dpi": 200,
        }
    )

    fig, ax = plt.subplots(figsize=(8.6, 3.8), constrained_layout=True)
    vmax = max(100, float(np.max(data)) + 2)
    image = draw_heatmap(ax, data, title, vmax)
    ax.set_ylabel("Dataset")

    cbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label(colorbar_label)

    subtitle = "Mean drop across retained architectures, preprocesses, and seeds"
    fig.text(0.5, -0.01, subtitle, ha="center", va="top", fontsize=10)

    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)


def plot_dual_heatmap(boundary_data: np.ndarray, interior_data: np.ndarray) -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 15,
            "axes.labelsize": 11,
            "figure.dpi": 200,
        }
    )

    vmax = max(100, float(np.max(boundary_data)), float(np.max(interior_data)) + 2)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.1), constrained_layout=True)
    image_left = draw_heatmap(axes[0], boundary_data, "Boundary IoU Drop", vmax)
    axes[0].set_ylabel("Dataset")
    draw_heatmap(axes[1], interior_data, "Interior IoU Drop", vmax)
    axes[1].set_ylabel("")

    cbar = fig.colorbar(image_left, ax=axes, fraction=0.032, pad=0.03)
    cbar.set_label("Average L4 Drop (%)")
    fig.text(0.5, -0.01, "Mean drop across retained architectures, preprocesses, and seeds", ha="center", va="top", fontsize=10)
    fig.savefig(OUT_DUAL_PNG, bbox_inches="tight")
    fig.savefig(OUT_DUAL_SVG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    boundary_heatmap, boundary_rows = compute_heatmap_values("boundary_miou")
    interior_heatmap, interior_rows = compute_heatmap_values("miou")
    write_csv(boundary_rows, OUT_BOUNDARY_CSV)
    write_csv(interior_rows, OUT_INTERIOR_CSV)
    plot_single_heatmap(
        boundary_heatmap,
        "Average L4 Robustness Loss",
        "boundary IoU Drop (%)",
        OUT_BOUNDARY_PNG,
        OUT_BOUNDARY_SVG,
    )
    plot_single_heatmap(
        interior_heatmap,
        "Average L4 Robustness Loss",
        "interior IoU Drop (%)",
        OUT_INTERIOR_PNG,
        OUT_INTERIOR_SVG,
    )
    plot_dual_heatmap(boundary_heatmap, interior_heatmap)
    print(OUT_BOUNDARY_PNG)
    print(OUT_BOUNDARY_SVG)
    print(OUT_BOUNDARY_CSV)
    print(OUT_INTERIOR_PNG)
    print(OUT_INTERIOR_SVG)
    print(OUT_INTERIOR_CSV)
    print(OUT_DUAL_PNG)
    print(OUT_DUAL_SVG)


if __name__ == "__main__":
    main()
