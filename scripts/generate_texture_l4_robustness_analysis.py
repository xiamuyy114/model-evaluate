from __future__ import annotations

from pathlib import Path
import json
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
# When SEGTRUE_PROJECT_ROOT is set, resolve everything against it instead.
PROJECT_ROOT = Path(os.environ.get("SEGTRUE_PROJECT_ROOT", PROJECT_ROOT))
SEGTRUE_SRC = PROJECT_ROOT / "src"
if str(SEGTRUE_SRC) not in sys.path:
    sys.path.insert(0, str(SEGTRUE_SRC))

from segtrue.constants import CONFIGS_DIR, DEGRADATION_EVAL_SEED
from segtrue.data.datasets import SegmentationDataset, discover_samples, filter_samples_by_image_names, load_dataset_spec
from segtrue.data.loaders import LoaderConfig, build_dataloader
from segtrue.data.transforms import input_channels_for_preprocess
from segtrue.degrade.registry import DEGRADATION_LEVELS
from segtrue.engine.checkpoint import load_checkpoint
from segtrue.engine.evaluator import evaluate_model
from segtrue.models.factory import build_model
from segtrue.utils.io import load_yaml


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
FIXED_SCATTER_METRIC = "michelson"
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
L4_LEVELS = [
    ("gaussian", "gaussian_l4"),
    ("salt_pepper", "sp_l4"),
    ("poisson", "poisson_l4"),
    ("blur", "blur_l4"),
    ("brightness_contrast", "bc_l4"),
]

METRICS_CSV = SUMMARY_ROOT / "texture_metrics_seed42_test.csv"
PER_IMAGE_L4_CSV = SUMMARY_ROOT / "texture_l4_robustness_per_image_seed42.csv"
GAINS_CSV = SUMMARY_ROOT / "texture_l4_robustness_gain_seed42.csv"
CORR_CSV = SUMMARY_ROOT / "texture_l4_robustness_correlation_seed42.csv"
SUMMARY_MD = SUMMARY_ROOT / "texture_l4_robustness_correlation_summary.md"
HEATMAP_PATH = FIG_ROOT / "fig_texture_l4_robustness_correlation_heatmap.png"
SCATTER_SMOOTH_PATH = FIG_ROOT / "fig_texture_l4_robustness_top_scatter_smooth.png"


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


def run_dir_for(dataset_key: str, preprocess: str) -> Path:
    return RUN_ROOT / f"{TASK_NAME}_{dataset_key}_preprocess" / dataset_key / ARCH_NAME / preprocess / SEED_NAME


def load_test_context(dataset_key: str) -> tuple[dict[str, object], list]:
    config_path = run_dir_for(dataset_key, BASE_PREPROCESS) / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    spec = load_dataset_spec(load_yaml(CONFIGS_DIR / "dataset" / f"{dataset_key}.yaml"))
    all_samples = discover_samples(spec)
    test_samples = filter_samples_by_image_names(all_samples, config["test_images"])
    return config, test_samples


def build_texture_table() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dataset_key, payload in DATASETS.items():
        config, _ = load_test_context(dataset_key)
        for image_name in sorted(config["test_images"]):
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


def _l4_params_for(label: str) -> tuple[str, dict[str, float]]:
    for degradation_name, specs in DEGRADATION_LEVELS.items():
        for spec in specs:
            if spec.label == label:
                return degradation_name, spec.params
    raise KeyError(label)


def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_per_image_l4_table() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    device = resolve_device()
    for dataset_key, payload in DATASETS.items():
        base_config, test_samples = load_test_context(dataset_key)
        degradation_seed = int(base_config.get("degradation_eval_seed", DEGRADATION_EVAL_SEED))
        for preprocess in [BASE_PREPROCESS, *PREPROCESS_ORDER]:
            run_dir = run_dir_for(dataset_key, preprocess)
            config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            batch_size = int(config.get("batch_size", 4))
            architecture = str(config["architecture"])
            clean_items = json.loads((run_dir / "per_image_clean.json").read_text(encoding="utf-8"))
            clean_lookup = {str(item["image_name"]): float(item["boundary_miou"]) for item in clean_items}

            model = build_model(
                architecture=architecture,
                in_channels=input_channels_for_preprocess(preprocess),
                pretrained=False,
            ).to(device)
            load_checkpoint(model, run_dir / "best.ckpt", device=device)

            for degradation_name, level_label in L4_LEVELS:
                _, params = _l4_params_for(level_label)
                dataset = SegmentationDataset(
                    samples=test_samples,
                    preprocess=preprocess,
                    degradation_name=degradation_name,
                    degradation_params=params,
                    degradation_seed=degradation_seed,
                )
                loader = build_dataloader(
                    dataset,
                    LoaderConfig(batch_size=batch_size, shuffle=False, drop_last=False),
                )
                result = evaluate_model(model, loader, device=device, threshold=0.5)
                for item in result.per_image:
                    image_name = str(item["image_name"])
                    clean_biou = clean_lookup[image_name]
                    degraded_biou = float(item["boundary_miou"])
                    l4_drop_pct = 100.0 * (clean_biou - degraded_biou) / clean_biou if clean_biou > 1e-8 else np.nan
                    rows.append(
                        {
                            "dataset_key": dataset_key,
                            "dataset_label": payload["label"],
                            "preprocess": preprocess,
                            "preprocess_label": PREPROCESS_LABELS[preprocess],
                            "image_name": image_name,
                            "degradation": degradation_name,
                            "level": level_label,
                            "clean_boundary_miou": clean_biou,
                            "degraded_boundary_miou": degraded_biou,
                            "l4_drop_pct": l4_drop_pct,
                        }
                    )

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    per_image_df = pd.DataFrame(rows).sort_values(
        ["dataset_key", "preprocess", "degradation", "image_name"]
    ).reset_index(drop=True)
    per_image_df.to_csv(PER_IMAGE_L4_CSV, index=False, encoding="utf-8-sig")
    return per_image_df


def build_gain_table(per_image_df: pd.DataFrame) -> pd.DataFrame:
    rgb_ref = (
        per_image_df[per_image_df["preprocess"] == BASE_PREPROCESS][
            ["dataset_key", "image_name", "degradation", "l4_drop_pct"]
        ]
        .rename(columns={"l4_drop_pct": "rgb_l4_drop_pct"})
        .copy()
    )
    merged = per_image_df.merge(rgb_ref, on=["dataset_key", "image_name", "degradation"], how="left")
    merged["l4_drop_reduction_pp"] = merged["rgb_l4_drop_pct"] - merged["l4_drop_pct"]

    aggregated = (
        merged.groupby(
            ["dataset_key", "dataset_label", "image_name", "preprocess", "preprocess_label"],
            as_index=False,
        )["l4_drop_reduction_pp"]
        .mean()
        .rename(columns={"l4_drop_reduction_pp": "avg_l4_drop_reduction_pp"})
    )

    wide = (
        aggregated.pivot_table(
            index=["dataset_key", "dataset_label", "image_name"],
            columns="preprocess",
            values="avg_l4_drop_reduction_pp",
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    for preprocess in PREPROCESS_ORDER:
        if preprocess not in wide:
            wide[preprocess] = np.nan
        wide[f"gain_{preprocess}_pp"] = wide[preprocess]

    gain_df = wide.sort_values(["dataset_key", "image_name"]).reset_index(drop=True)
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
    fig.suptitle("Texture Strength vs L4 Robustness Gain (average L4 Drop% reduction over RGB, seed 42 test split)", fontsize=15, fontweight="bold")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.035, pad=0.03)
    cbar.set_label("Spearman rho", fontsize=11, fontweight="bold")
    fig.savefig(HEATMAP_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def choose_top_pairs(corr_df: pd.DataFrame) -> pd.DataFrame:
    selected: list[pd.Series] = []
    for dataset_key in DATASETS:
        subset = corr_df[
            (corr_df["dataset_key"] == dataset_key)
            & (corr_df["texture_metric"] == FIXED_SCATTER_METRIC)
        ].copy()
        significant = subset[subset["significant_fdr05"]].copy()
        candidate = significant if not significant.empty else subset
        candidate = candidate.assign(abs_rho=candidate["rho"].abs()).sort_values(["abs_rho", "p_value"], ascending=[False, True])
        selected.extend(candidate.head(2).itertuples(index=False))
    return pd.DataFrame(selected).reset_index(drop=True)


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
    x_all = df[FIXED_SCATTER_METRIC].to_numpy(dtype=np.float64)
    x_pad = 0.04 * max(x_all.max() - x_all.min(), 1e-8)
    x_limits = (x_all.min() - x_pad, x_all.max() + x_pad)
    for ax, (_, pair) in zip(axes.ravel(), pairs.iterrows()):
        dataset_key = str(pair["dataset_key"])
        subset = df[df["dataset_key"] == dataset_key]
        metric = FIXED_SCATTER_METRIC
        preprocess = str(pair["preprocess"])
        x = subset[metric].to_numpy(dtype=np.float64)
        y = subset[f"gain_{preprocess}_pp"].to_numpy(dtype=np.float64)
        ax.scatter(x, y, s=28, alpha=0.55, color=DATASETS[dataset_key]["color"], edgecolors="white", linewidth=0.35)
        x_smooth, y_smooth = moving_average_smoother(x, y, frac=0.28 if len(x) >= 90 else 0.34)
        ax.plot(x_smooth, y_smooth, color="#111111", linewidth=2.0)
        ax.set_title(f"{pair['dataset_label']}: {METRIC_LABELS[metric]} vs {pair['preprocess_label']} robustness gain", fontsize=11, fontweight="bold")
        ax.set_xlabel(METRIC_LABELS[metric], fontsize=10)
        ax.set_ylabel("Average L4 Drop reduction over RGB (pp)", fontsize=10)
        ax.set_xlim(*x_limits)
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
    fig.suptitle("Representative Michelson-Robustness Associations (Smoothed Trend)", fontsize=15, fontweight="bold")
    fig.savefig(SCATTER_SMOOTH_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_summary(corr_df: pd.DataFrame, pairs: pd.DataFrame) -> None:
    lines = [
        "# Texture Strength vs L4 Robustness Gain",
        "",
        "Settings:",
        "- Architecture: U-Net (dim1 preprocessing benchmark)",
        "- Metric: average L4 Drop% reduction over RGB, computed on the seed 42 test split",
        "- L4 suite: gaussian_l4, sp_l4, poisson_l4, blur_l4, bc_l4",
        "- Positive gain means lower average L4 boundary-IoU drop than RGB baseline",
        "- Correlation: Spearman rho",
        "- Multiple testing: Benjamini-Hochberg FDR within each dataset",
        "",
        "Top pairs selected for scatter plots:",
        "",
    ]
    for _, row in pairs.iterrows():
        lines.append(
            f"- {row['dataset_label']}: {METRIC_LABELS[FIXED_SCATTER_METRIC]} vs {row['preprocess_label']} robustness gain, "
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
    per_image_l4_df = build_per_image_l4_table()
    gain_df = build_gain_table(per_image_l4_df)
    merged = texture_df.merge(gain_df, on=["dataset_key", "dataset_label", "image_name"], how="inner")
    corr_df = build_correlation_table(merged)
    pairs = choose_top_pairs(corr_df)
    draw_heatmap(corr_df)
    draw_top_scatter_smooth(merged, pairs)
    save_summary(corr_df, pairs)

    print(METRICS_CSV)
    print(PER_IMAGE_L4_CSV)
    print(GAINS_CSV)
    print(CORR_CSV)
    print(SUMMARY_MD)
    print(HEATMAP_PATH)
    print(SCATTER_SMOOTH_PATH)


if __name__ == "__main__":
    main()
