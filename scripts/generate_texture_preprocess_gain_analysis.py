from __future__ import annotations

from pathlib import Path
import json
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = Path(os.environ.get("SEGTRUE_PROJECT_ROOT", PROJECT_ROOT))
# Override the dataset root by setting SEGTRUE_DATA_ROOT (expected layout:
# $DATA_ROOT/{316l,tio}/{micrographs,masks}). Defaults to <repo>/datasets.
DATA_ROOT = Path(os.environ.get("SEGTRUE_DATA_ROOT", PROJECT_ROOT / "datasets"))
RUN_ROOT = PROJECT_ROOT / "results" / "runs"
SUMMARY_ROOT = PROJECT_ROOT / "results" / "summaries"
FIG_ROOT = PROJECT_ROOT / "results" / "paper_figures_v2"

SEED_NAME = "seed_42"
TASK_NAME = "dim1"
ARCH_NAME = "unet_r34"
BASE_PREPROCESS = "rgb"
PREPROCESS_ORDER = ["sobel", "canny", "gabor", "sobel_gabor", "clahe", "lbp"]
PREPROCESS_LABELS = {
    "rgb": "RGB",
    "sobel": "Sobel",
    "canny": "Canny",
    "gabor": "Gabor",
    "sobel_gabor": "Sobel+Gabor",
    "clahe": "CLAHE",
    "lbp": "LBP",
}
METRIC_ORDER = [
    "gray_std",
    "lap_var",
    "michelson",
    "weber",
    "grad_boundary",
    "grad_ratio",
]
METRIC_LABELS = {
    "gray_std": "Gray std",
    "lap_var": "Laplacian var",
    "michelson": "Michelson",
    "weber": "Weber",
    "grad_boundary": "Boundary gradient",
    "grad_ratio": "Gradient ratio",
}
DATASETS = {
    "316l": {
        "label": "316L",
        "image_dir": DATA_ROOT / "316l" / "micrographs",
        "mask_dir": DATA_ROOT / "316l" / "masks",
        "color": "#3d6f8f",
    },
    "tio": {
        "label": "Ti alloy",
        "image_dir": DATA_ROOT / "tio" / "micrographs",
        "mask_dir": DATA_ROOT / "tio" / "masks",
        "color": "#ba6b2f",
    },
}

METRICS_CSV = SUMMARY_ROOT / "texture_metrics_seed42_test.csv"
GAINS_CSV = SUMMARY_ROOT / "texture_preprocess_gain_seed42.csv"
CORR_CSV = SUMMARY_ROOT / "texture_preprocess_correlation_seed42.csv"
SUMMARY_MD = SUMMARY_ROOT / "texture_preprocess_correlation_summary.md"
HEATMAP_PATH = FIG_ROOT / "fig_texture_preprocess_gain_correlation_heatmap.png"
SCATTER_PATH = FIG_ROOT / "fig_texture_preprocess_gain_top_scatter.png"
SCATTER_SMOOTH_PATH = FIG_ROOT / "fig_texture_preprocess_gain_top_scatter_smooth.png"


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.empty(n, dtype=np.float64)
    running = 1.0
    for idx in range(n - 1, -1, -1):
        rank = idx + 1
        value = ranked[idx] * n / rank
        running = min(running, value)
        adjusted[idx] = min(running, 1.0)
    out = np.empty(n, dtype=np.float64)
    out[order] = adjusted
    return out.tolist()


def load_boundary_band(mask_path: Path) -> np.ndarray:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(mask_path)
    white = mask > 127
    boundary = white if white.mean() < 0.5 else ~white
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.dilate((boundary.astype(np.uint8) * 255), kernel, iterations=1) > 0


def texture_metrics(image_path: Path, mask_path: Path) -> dict[str, float]:
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(image_path)
    boundary_band = load_boundary_band(mask_path)
    boundary_values = gray[boundary_band].astype(np.float64)
    interior_values = gray[~boundary_band].astype(np.float64)
    if len(boundary_values) < 10 or len(interior_values) < 10:
        raise ValueError(f"Too few boundary/interior pixels: {image_path.name}")

    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sobel_x**2 + sobel_y**2)

    mu_boundary = float(boundary_values.mean())
    mu_interior = float(interior_values.mean())
    grad_boundary = float(grad_mag[boundary_band].mean())
    grad_interior = float(grad_mag[~boundary_band].mean())

    return {
        "gray_std": float(gray.std()),
        "lap_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "michelson": abs(mu_boundary - mu_interior) / (mu_boundary + mu_interior) if (mu_boundary + mu_interior) > 0 else 0.0,
        "weber": abs(mu_boundary - mu_interior) / mu_interior if mu_interior > 0 else 0.0,
        "grad_boundary": grad_boundary,
        "grad_ratio": grad_boundary / max(grad_interior, 1e-8),
    }


def load_test_images(dataset_key: str) -> list[str]:
    config_path = (
        RUN_ROOT
        / f"{TASK_NAME}_{dataset_key}_preprocess"
        / dataset_key
        / ARCH_NAME
        / BASE_PREPROCESS
        / SEED_NAME
        / "config.json"
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return sorted(config["test_images"])


def build_texture_table() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dataset_key, payload in DATASETS.items():
        for image_name in load_test_images(dataset_key):
            image_path = payload["image_dir"] / image_name
            mask_path = payload["mask_dir"] / image_name.replace("RG", "RGMask", 1)
            row = {
                "dataset_key": dataset_key,
                "dataset_label": payload["label"],
                "image_name": image_name,
            }
            row.update(texture_metrics(image_path, mask_path))
            rows.append(row)
    texture_df = pd.DataFrame(rows).sort_values(["dataset_key", "image_name"]).reset_index(drop=True)
    SUMMARY_ROOT.mkdir(parents=True, exist_ok=True)
    texture_df.to_csv(METRICS_CSV, index=False, encoding="utf-8-sig")
    return texture_df


def build_gain_table() -> pd.DataFrame:
    dataset_tables: list[pd.DataFrame] = []
    for dataset_key, payload in DATASETS.items():
        task_root = RUN_ROOT / f"{TASK_NAME}_{dataset_key}_preprocess" / dataset_key / ARCH_NAME
        tables: list[pd.DataFrame] = []
        for preprocess in [BASE_PREPROCESS, *PREPROCESS_ORDER]:
            json_path = task_root / preprocess / SEED_NAME / "per_image_clean.json"
            items = json.loads(json_path.read_text(encoding="utf-8"))
            frame = pd.DataFrame(items)[["image_name", "boundary_miou"]].rename(columns={"boundary_miou": preprocess})
            tables.append(frame.set_index("image_name"))
        merged = pd.concat(tables, axis=1).reset_index()
        for preprocess in PREPROCESS_ORDER:
            merged[f"gain_{preprocess}_pp"] = (merged[preprocess] - merged[BASE_PREPROCESS]) * 100.0
        merged.insert(0, "dataset_label", payload["label"])
        merged.insert(0, "dataset_key", dataset_key)
        dataset_tables.append(merged)
    gain_df = pd.concat(dataset_tables, ignore_index=True).sort_values(["dataset_key", "image_name"]).reset_index(drop=True)
    gain_df.to_csv(GAINS_CSV, index=False, encoding="utf-8-sig")
    return gain_df


def build_correlation_table(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dataset_key, payload in DATASETS.items():
        subset = df[df["dataset_key"] == dataset_key].copy()
        p_values: list[float] = []
        temp_rows: list[dict[str, object]] = []
        for metric in METRIC_ORDER:
            for preprocess in PREPROCESS_ORDER:
                gain_col = f"gain_{preprocess}_pp"
                rho, p_value = spearmanr(subset[metric], subset[gain_col])
                row = {
                    "dataset_key": dataset_key,
                    "dataset_label": payload["label"],
                    "texture_metric": metric,
                    "texture_metric_label": METRIC_LABELS[metric],
                    "preprocess": preprocess,
                    "preprocess_label": PREPROCESS_LABELS[preprocess],
                    "n_images": int(len(subset)),
                    "rho": float(rho),
                    "p_value": float(p_value),
                }
                temp_rows.append(row)
                p_values.append(float(p_value))
        q_values = benjamini_hochberg(p_values)
        for row, q_value in zip(temp_rows, q_values):
            row["q_value"] = float(q_value)
            row["significant_fdr05"] = bool(q_value < 0.05)
            rows.append(row)
    corr_df = pd.DataFrame(rows).sort_values(["dataset_key", "texture_metric", "preprocess"]).reset_index(drop=True)
    corr_df.to_csv(CORR_CSV, index=False, encoding="utf-8-sig")
    return corr_df


def draw_heatmap(corr_df: pd.DataFrame) -> None:
    FIG_ROOT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0), sharey=True, constrained_layout=True)
    for ax, (dataset_key, payload) in zip(axes, DATASETS.items()):
        subset = corr_df[corr_df["dataset_key"] == dataset_key]
        pivot = subset.pivot_table(
            index="texture_metric",
            columns="preprocess",
            values="rho",
        ).reindex(index=METRIC_ORDER, columns=PREPROCESS_ORDER)
        im = ax.imshow(pivot.values, cmap="RdBu_r", vmin=-0.65, vmax=0.65, aspect="auto")
        ax.set_title(payload["label"], fontsize=13, fontweight="bold")
        ax.set_xticks(range(len(PREPROCESS_ORDER)))
        ax.set_xticklabels([PREPROCESS_LABELS[name] for name in PREPROCESS_ORDER], rotation=35, ha="right")
        ax.set_yticks(range(len(METRIC_ORDER)))
        ax.set_yticklabels([METRIC_LABELS[name] for name in METRIC_ORDER])

        lookup = subset.set_index(["texture_metric", "preprocess"])
        for row_idx, metric in enumerate(METRIC_ORDER):
            for col_idx, preprocess in enumerate(PREPROCESS_ORDER):
                rho = float(pivot.loc[metric, preprocess])
                q_value = float(lookup.loc[(metric, preprocess), "q_value"])
                marker = "*" if q_value < 0.05 else ""
                color = "white" if abs(rho) > 0.31 else "#2b1d0e"
                ax.text(col_idx, row_idx, f"{rho:+.2f}{marker}", ha="center", va="center", fontsize=9.5, color=color)
    fig.suptitle("Texture Strength vs Preprocessing Gain (Boundary IoU gain over RGB, seed 42 test split)", fontsize=15, fontweight="bold")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.035, pad=0.03)
    cbar.set_label("Spearman rho", fontsize=11, fontweight="bold")
    fig.savefig(HEATMAP_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def choose_top_pairs(corr_df: pd.DataFrame) -> pd.DataFrame:
    selected: list[pd.Series] = []
    for dataset_key in DATASETS:
        subset = corr_df[corr_df["dataset_key"] == dataset_key].copy()
        significant = subset[subset["significant_fdr05"]].copy()
        candidate = significant if not significant.empty else subset
        candidate = candidate.assign(abs_rho=candidate["rho"].abs()).sort_values(["abs_rho", "p_value"], ascending=[False, True])
        picked_preprocess: set[str] = set()
        for _, row in candidate.iterrows():
            if row["preprocess"] in picked_preprocess:
                continue
            selected.append(row)
            picked_preprocess.add(str(row["preprocess"]))
            if len(picked_preprocess) == 2:
                break
    out = pd.DataFrame(selected).reset_index(drop=True)
    return out


def draw_top_scatter(df: pd.DataFrame, pairs: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.0), constrained_layout=True)
    for ax, (_, pair) in zip(axes.ravel(), pairs.iterrows()):
        dataset_key = str(pair["dataset_key"])
        subset = df[df["dataset_key"] == dataset_key]
        metric = str(pair["texture_metric"])
        preprocess = str(pair["preprocess"])
        x = subset[metric].to_numpy(dtype=np.float64)
        y = subset[f"gain_{preprocess}_pp"].to_numpy(dtype=np.float64)
        ax.scatter(x, y, s=28, alpha=0.8, color=DATASETS[dataset_key]["color"], edgecolors="white", linewidth=0.35)
        slope, intercept = np.polyfit(x, y, 1)
        x_line = np.linspace(x.min(), x.max(), 200)
        ax.plot(x_line, slope * x_line + intercept, color="#222222", linewidth=1.4)
        ax.set_title(f"{pair['dataset_label']}: {pair['texture_metric_label']} vs {pair['preprocess_label']} gain", fontsize=11, fontweight="bold")
        ax.set_xlabel(pair["texture_metric_label"], fontsize=10)
        ax.set_ylabel("Boundary IoU gain over RGB (pp)", fontsize=10)
        ax.grid(alpha=0.22, linewidth=0.7)
        ax.text(
            0.03,
            0.97,
            f"rho={pair['rho']:+.2f}\nq={pair['q_value']:.3g}\nn={int(pair['n_images'])}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#888888"},
        )
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.suptitle("Representative Texture–Gain Associations", fontsize=15, fontweight="bold")
    if fig._suptitle is not None:
        fig._suptitle.set_text("Representative Texture-Gain Associations")
    fig.savefig(SCATTER_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def moving_average_smoother(x: np.ndarray, y: np.ndarray, frac: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]
    n = len(x_sorted)
    window = max(9, int(np.ceil(frac * n)))
    if window % 2 == 0:
        window += 1
    half = window // 2
    y_smooth = np.empty(n, dtype=np.float64)
    for idx in range(n):
        left = max(0, idx - half)
        right = min(n, idx + half + 1)
        y_smooth[idx] = y_sorted[left:right].mean()
    return x_sorted, y_smooth


def draw_top_scatter_smooth(df: pd.DataFrame, pairs: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.0), constrained_layout=True)
    for ax, (_, pair) in zip(axes.ravel(), pairs.iterrows()):
        dataset_key = str(pair["dataset_key"])
        subset = df[df["dataset_key"] == dataset_key]
        metric = str(pair["texture_metric"])
        preprocess = str(pair["preprocess"])
        x = subset[metric].to_numpy(dtype=np.float64)
        y = subset[f"gain_{preprocess}_pp"].to_numpy(dtype=np.float64)
        ax.scatter(x, y, s=28, alpha=0.55, color=DATASETS[dataset_key]["color"], edgecolors="white", linewidth=0.35)
        x_smooth, y_smooth = moving_average_smoother(x, y, frac=0.28 if len(x) >= 90 else 0.34)
        ax.plot(x_smooth, y_smooth, color="#111111", linewidth=2.0)
        ax.set_title(f"{pair['dataset_label']}: {pair['texture_metric_label']} vs {pair['preprocess_label']} gain", fontsize=11, fontweight="bold")
        ax.set_xlabel(pair["texture_metric_label"], fontsize=10)
        ax.set_ylabel("Boundary IoU gain over RGB (pp)", fontsize=10)
        ax.grid(alpha=0.22, linewidth=0.7)
        ax.text(
            0.03,
            0.97,
            f"rho={pair['rho']:+.2f}\nq={pair['q_value']:.3g}\nn={int(pair['n_images'])}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#888888"},
        )
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.suptitle("Representative Texture-Gain Associations (Smoothed Trend)", fontsize=15, fontweight="bold")
    fig.savefig(SCATTER_SMOOTH_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_summary(corr_df: pd.DataFrame, pairs: pd.DataFrame) -> None:
    lines = [
        "# Texture Strength vs Preprocessing Gain",
        "",
        "Settings:",
        "- Architecture: U-Net (dim1 preprocessing benchmark)",
        "- Metric: boundary IoU gain over RGB, computed on the seed 42 test split",
        "- Correlation: Spearman rho",
        "- Multiple testing: Benjamini-Hochberg FDR within each dataset",
        "",
        "Top pairs selected for scatter plots:",
        "",
    ]
    for _, row in pairs.iterrows():
        lines.append(
            f"- {row['dataset_label']}: {row['texture_metric_label']} vs {row['preprocess_label']} gain, "
            f"rho={row['rho']:+.3f}, p={row['p_value']:.3g}, q={row['q_value']:.3g}, n={int(row['n_images'])}."
        )
    lines.extend(["", "Strongest correlations by dataset:", ""])
    for dataset_key, payload in DATASETS.items():
        subset = corr_df[corr_df["dataset_key"] == dataset_key].copy()
        subset = subset.assign(abs_rho=subset["rho"].abs()).sort_values(["abs_rho", "p_value"], ascending=[False, True]).head(8)
        lines.append(f"## {payload['label']}")
        lines.append("")
        lines.append("| Texture metric | Preprocess | rho | p | q |")
        lines.append("|---|---|---:|---:|---:|")
        for _, row in subset.iterrows():
            lines.append(
                f"| {row['texture_metric_label']} | {row['preprocess_label']} | "
                f"{row['rho']:+.3f} | {row['p_value']:.3g} | {row['q_value']:.3g} |"
            )
        lines.append("")
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    texture_df = build_texture_table()
    gain_df = build_gain_table()
    merged = texture_df.merge(gain_df, on=["dataset_key", "dataset_label", "image_name"], how="inner")
    corr_df = build_correlation_table(merged)
    pairs = choose_top_pairs(corr_df)
    draw_heatmap(corr_df)
    draw_top_scatter(merged, pairs)
    draw_top_scatter_smooth(merged, pairs)
    save_summary(corr_df, pairs)

    print(METRICS_CSV)
    print(GAINS_CSV)
    print(CORR_CSV)
    print(SUMMARY_MD)
    print(HEATMAP_PATH)
    print(SCATTER_PATH)
    print(SCATTER_SMOOTH_PATH)


if __name__ == "__main__":
    main()
