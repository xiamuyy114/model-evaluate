from __future__ import annotations

import os
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Override the dataset root by setting SEGTRUE_DATA_ROOT (expected layout:
# $DATA_ROOT/{316l,tio}/{micrographs,masks}). Defaults to <repo>/datasets.
DATA_ROOT = Path(os.environ.get("SEGTRUE_DATA_ROOT", PROJECT_ROOT / "datasets"))
OUT_DIR = PROJECT_ROOT / "results" / "paper_figures_v2"
OUT_PATH = OUT_DIR / "fig_boundary_contrast_hist_examples.png"

EXAMPLES = [
    (
        "316L (OM)",
        DATA_ROOT / "316l" / "micrographs" / "RG18_1_4.jpg",
        DATA_ROOT / "316l" / "masks" / "RGMask18_1_4.jpg",
        "#3d6f8f",
    ),
    (
        "Ti alloy (OM)",
        DATA_ROOT / "tio" / "micrographs" / "RG1_9_8.jpg",
        DATA_ROOT / "tio" / "masks" / "RGMask1_9_8.jpg",
        "#ba6b2f",
    ),
]


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Failed to read mask: {path}")
    # The historical masks are not polarity-consistent in their visual
    # conventions. The grain boundary is the thinner class, so use the smaller
    # binary side as the boundary foreground before building the local band.
    white = mask > 127
    boundary = white if white.mean() < 0.5 else ~white
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.dilate((boundary.astype(np.uint8) * 255), kernel, iterations=1) > 0


def overlay_boundary(rgb: np.ndarray, boundary_band: np.ndarray) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    color = np.array([255, 40, 40], dtype=np.float32)
    alpha = 0.42
    out[boundary_band] = (1.0 - alpha) * out[boundary_band] + alpha * color
    return np.clip(out, 0, 255).astype(np.uint8)


def contrast_metrics(gray: np.ndarray, boundary_band: np.ndarray) -> dict[str, float | np.ndarray]:
    boundary_values = gray[boundary_band].astype(np.float64)
    interior_values = gray[~boundary_band].astype(np.float64)
    if len(boundary_values) < 10 or len(interior_values) < 10:
        raise ValueError("Too few boundary or interior pixels for contrast statistics")

    mu_boundary = float(boundary_values.mean())
    mu_interior = float(interior_values.mean())
    michelson = abs(mu_boundary - mu_interior) / (mu_boundary + mu_interior) if (mu_boundary + mu_interior) > 0 else 0.0
    weber = abs(mu_boundary - mu_interior) / mu_interior if mu_interior > 0 else 0.0
    return {
        "boundary_values": boundary_values,
        "interior_values": interior_values,
        "mu_boundary": mu_boundary,
        "mu_interior": mu_interior,
        "michelson": michelson,
        "weber": weber,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        nrows=len(EXAMPLES),
        ncols=2,
        figsize=(9.4, 6.0),
        gridspec_kw={"width_ratios": [1.05, 1.45]},
    )
    legend_handles = []
    legend_labels = []

    for row, (label, image_path, mask_path, color) in enumerate(EXAMPLES):
        rgb = load_rgb(image_path)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        boundary_band = load_mask(mask_path)
        stats = contrast_metrics(gray, boundary_band)

        ax_img = axes[row, 0]
        ax_hist = axes[row, 1]

        ax_img.imshow(overlay_boundary(rgb, boundary_band))
        ax_img.set_title(f"{label}\nBoundary band overlay", fontsize=11, fontweight="bold")
        ax_img.axis("off")

        ax_hist.hist(
            stats["interior_values"],
            bins=64,
            range=(0, 255),
            density=True,
            color="#7f7f7f",
            alpha=0.45,
            edgecolor="white",
            linewidth=0.2,
            label=f"Interior, mean={stats['mu_interior']:.1f}",
        )
        ax_hist.hist(
            stats["boundary_values"],
            bins=64,
            range=(0, 255),
            density=True,
            color=color,
            alpha=0.72,
            edgecolor="white",
            linewidth=0.2,
            label=f"Boundary band, mean={stats['mu_boundary']:.1f}",
        )
        ax_hist.axvline(stats["mu_interior"], color="#505050", linestyle="--", linewidth=1.2)
        ax_hist.axvline(stats["mu_boundary"], color=color, linestyle="-", linewidth=1.4)
        ax_hist.set_xlim(0, 255)
        ax_hist.set_xlabel("Gray intensity (0-255)", fontsize=10)
        ax_hist.set_ylabel("Density", fontsize=10)
        ax_hist.set_title(
            f"Michelson={stats['michelson']:.3f}, Weber={stats['weber']:.3f}",
            fontsize=11,
            fontweight="bold",
        )
        ax_hist.grid(axis="y", alpha=0.22, linewidth=0.7)
        legend_handles.extend(
            [
                Patch(facecolor="#7f7f7f", alpha=0.45, edgecolor="white"),
                Patch(facecolor=color, alpha=0.72, edgecolor="white"),
            ]
        )
        legend_labels.extend(
            [
                f"{label}: Interior, mean={stats['mu_interior']:.1f}",
                f"{label}: Boundary band, mean={stats['mu_boundary']:.1f}",
            ]
        )
        for spine in ("top", "right"):
            ax_hist.spines[spine].set_visible(False)

    fig.legend(
        legend_handles,
        legend_labels,
        frameon=False,
        fontsize=8.8,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.015),
        columnspacing=1.6,
        handlelength=2.0,
    )
    plt.tight_layout(pad=1.1, w_pad=1.5, h_pad=1.4, rect=(0, 0.10, 1, 1))
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(OUT_PATH)


if __name__ == "__main__":
    main()
