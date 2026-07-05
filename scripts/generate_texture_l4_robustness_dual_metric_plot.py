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
TEXTURE_CSV = SUMMARY_ROOT / "texture_metrics_seed42_test.csv"
PER_IMAGE_DUAL_CSV = SUMMARY_ROOT / "texture_l4_robustness_per_image_seed42_dual_metric.csv"
GAIN_DUAL_CSV = SUMMARY_ROOT / "texture_l4_robustness_gain_seed42_dual_metric.csv"
CORR_DUAL_CSV = SUMMARY_ROOT / "texture_l4_robustness_correlation_seed42_dual_metric.csv"
SUMMARY_DUAL_MD = SUMMARY_ROOT / "texture_l4_robustness_dual_metric_summary.md"
SCATTER_DUAL_PNG = FIG_ROOT / "fig_texture_l4_robustness_top_scatter_dual_metric.png"
SCATTER_DUAL_SVG = FIG_ROOT / "fig_texture_l4_robustness_top_scatter_dual_metric.svg"

TARGET_METRICS = [
    ("boundary", "boundary_miou", "Boundary IoU"),
    ("interior", "miou", "Interior IoU"),
]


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


def build_texture_table() -> pd.DataFrame:
    if TEXTURE_CSV.exists():
        return pd.read_csv(TEXTURE_CSV)
    rows: list[dict[str, object]] = []
    for dataset_key, payload in DATASETS.items():
        config_path = RUN_ROOT / f"{TASK_NAME}_{dataset_key}_preprocess" / dataset_key / ARCH_NAME / BASE_PREPROCESS / SEED_NAME / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        for image_name in sorted(config["test_images"]):
            image_path = payload["image_dir"] / image_name
            mask_path = payload["mask_dir"] / image_name.replace("RG", "RGMask", 1)
            row = {"dataset_key": dataset_key, "dataset_label": payload["label"], "image_name": image_name}
            row.update(texture_metrics(image_path, mask_path))
            rows.append(row)
    df = pd.DataFrame(rows).sort_values(["dataset_key", "image_name"]).reset_index(drop=True)
    df.to_csv(TEXTURE_CSV, index=False, encoding="utf-8-sig")
    return df


def run_dir_for(dataset_key: str, preprocess: str) -> Path:
    return RUN_ROOT / f"{TASK_NAME}_{dataset_key}_preprocess" / dataset_key / ARCH_NAME / preprocess / SEED_NAME


def load_test_context(dataset_key: str) -> tuple[dict[str, object], list]:
    config_path = run_dir_for(dataset_key, BASE_PREPROCESS) / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    spec = load_dataset_spec(load_yaml(CONFIGS_DIR / "dataset" / f"{dataset_key}.yaml"))
    all_samples = discover_samples(spec)
    test_samples = filter_samples_by_image_names(all_samples, config["test_images"])
    return config, test_samples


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


def build_per_image_dual_table() -> pd.DataFrame:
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
            clean_lookup = {
                str(item["image_name"]): {
                    "boundary_miou": float(item.get("boundary_miou", item["miou"])),
                    "miou": float(item.get("interior_miou", item["miou"])),
                }
                for item in clean_items
            }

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
                loader = build_dataloader(dataset, LoaderConfig(batch_size=batch_size, shuffle=False, drop_last=False))
                result = evaluate_model(model, loader, device=device, threshold=0.5)
                for item in result.per_image:
                    image_name = str(item["image_name"])
                    clean_boundary = clean_lookup[image_name]["boundary_miou"]
                    clean_interior = clean_lookup[image_name]["miou"]
                    degraded_boundary = float(item.get("boundary_miou", item["miou"]))
                    degraded_interior = float(item.get("interior_miou", item["miou"]))
                    boundary_drop = 100.0 * (clean_boundary - degraded_boundary) / clean_boundary if clean_boundary > 1e-8 else np.nan
                    interior_drop = 100.0 * (clean_interior - degraded_interior) / clean_interior if clean_interior > 1e-8 else np.nan
                    rows.append(
                        {
                            "dataset_key": dataset_key,
                            "dataset_label": payload["label"],
                            "preprocess": preprocess,
                            "preprocess_label": PREPROCESS_LABELS[preprocess],
                            "image_name": image_name,
                            "degradation": degradation_name,
                            "level": level_label,
                            "clean_boundary_miou": clean_boundary,
                            "degraded_boundary_miou": degraded_boundary,
                            "boundary_l4_drop_pct": boundary_drop,
                            "clean_interior_miou": clean_interior,
                            "degraded_interior_miou": degraded_interior,
                            "interior_l4_drop_pct": interior_drop,
                        }
                    )

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    df = pd.DataFrame(rows).sort_values(["dataset_key", "preprocess", "degradation", "image_name"]).reset_index(drop=True)
    df.to_csv(PER_IMAGE_DUAL_CSV, index=False, encoding="utf-8-sig")
    return df


def build_gain_table(per_image_df: pd.DataFrame) -> pd.DataFrame:
    rgb_ref = (
        per_image_df[per_image_df["preprocess"] == BASE_PREPROCESS][
            ["dataset_key", "image_name", "degradation", "boundary_l4_drop_pct", "interior_l4_drop_pct"]
        ]
        .rename(
            columns={
                "boundary_l4_drop_pct": "rgb_boundary_l4_drop_pct",
                "interior_l4_drop_pct": "rgb_interior_l4_drop_pct",
            }
        )
        .copy()
    )
    merged = per_image_df.merge(rgb_ref, on=["dataset_key", "image_name", "degradation"], how="left")
    merged["boundary_gain_pp"] = merged["rgb_boundary_l4_drop_pct"] - merged["boundary_l4_drop_pct"]
    merged["interior_gain_pp"] = merged["rgb_interior_l4_drop_pct"] - merged["interior_l4_drop_pct"]

    aggregated = (
        merged.groupby(["dataset_key", "dataset_label", "image_name", "preprocess", "preprocess_label"], as_index=False)[
            ["boundary_gain_pp", "interior_gain_pp"]
        ]
        .mean()
        .rename(
            columns={
                "boundary_gain_pp": "avg_boundary_gain_pp",
                "interior_gain_pp": "avg_interior_gain_pp",
            }
        )
    )

    wide_frames = []
    for metric_name, value_col in [("boundary", "avg_boundary_gain_pp"), ("interior", "avg_interior_gain_pp")]:
        wide = (
            aggregated.pivot_table(
                index=["dataset_key", "dataset_label", "image_name"],
                columns="preprocess",
                values=value_col,
            )
            .reset_index()
            .rename_axis(None, axis=1)
        )
        for preprocess in PREPROCESS_ORDER:
            if preprocess not in wide:
                wide[preprocess] = np.nan
            wide[f"{metric_name}_gain_{preprocess}_pp"] = wide[preprocess]
        wide = wide.drop(columns=PREPROCESS_ORDER)
        wide_frames.append(wide)

    gain_df = wide_frames[0].merge(wide_frames[1], on=["dataset_key", "dataset_label", "image_name"], how="inner")
    gain_df = gain_df.sort_values(["dataset_key", "image_name"]).reset_index(drop=True)
    gain_df.to_csv(GAIN_DUAL_CSV, index=False, encoding="utf-8-sig")
    return gain_df


def build_correlation_table(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for metric_name, _, metric_label in TARGET_METRICS:
        for dataset_key, payload in DATASETS.items():
            subset = df[df["dataset_key"] == dataset_key].copy()
            p_values: list[float] = []
            temp_rows: list[dict[str, object]] = []
            for preprocess in PREPROCESS_ORDER:
                gain_col = f"{metric_name}_gain_{preprocess}_pp"
                rho, p_value = spearmanr(subset[FIXED_SCATTER_METRIC], subset[gain_col])
                row = {
                    "metric_family": metric_name,
                    "metric_family_label": metric_label,
                    "dataset_key": dataset_key,
                    "dataset_label": payload["label"],
                    "texture_metric": FIXED_SCATTER_METRIC,
                    "texture_metric_label": METRIC_LABELS[FIXED_SCATTER_METRIC],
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
    corr_df = pd.DataFrame(rows).sort_values(["metric_family", "dataset_key", "preprocess"]).reset_index(drop=True)
    corr_df.to_csv(CORR_DUAL_CSV, index=False, encoding="utf-8-sig")
    return corr_df


def choose_top_pairs(corr_df: pd.DataFrame) -> pd.DataFrame:
    selected = []
    for metric_name, _, metric_label in TARGET_METRICS:
        for dataset_key in DATASETS:
            subset = corr_df[
                (corr_df["metric_family"] == metric_name)
                & (corr_df["dataset_key"] == dataset_key)
            ].copy()
            significant = subset[subset["significant_fdr05"]].copy()
            candidate = significant if not significant.empty else subset
            candidate = candidate.assign(abs_rho=candidate["rho"].abs()).sort_values(["abs_rho", "p_value"], ascending=[False, True])
            selected.append(candidate.iloc[0])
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


def draw_top_scatter_dual(df: pd.DataFrame, pairs: pd.DataFrame) -> None:
    FIG_ROOT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.2), constrained_layout=True)
    x_all = df[FIXED_SCATTER_METRIC].to_numpy(dtype=np.float64)
    x_pad = 0.04 * max(x_all.max() - x_all.min(), 1e-8)
    x_limits = (x_all.min() - x_pad, x_all.max() + x_pad)

    position_map = {
        ("boundary", "316l"): (0, 0),
        ("boundary", "tio"): (0, 1),
        ("interior", "316l"): (1, 0),
        ("interior", "tio"): (1, 1),
    }

    for _, pair in pairs.iterrows():
        row_idx, col_idx = position_map[(str(pair["metric_family"]), str(pair["dataset_key"]))]
        ax = axes[row_idx, col_idx]
        dataset_key = str(pair["dataset_key"])
        subset = df[df["dataset_key"] == dataset_key]
        preprocess = str(pair["preprocess"])
        gain_col = f"{pair['metric_family']}_gain_{preprocess}_pp"
        x = subset[FIXED_SCATTER_METRIC].to_numpy(dtype=np.float64)
        y = subset[gain_col].to_numpy(dtype=np.float64)
        ax.scatter(x, y, s=28, alpha=0.55, color=DATASETS[dataset_key]["color"], edgecolors="white", linewidth=0.35)
        x_smooth, y_smooth = moving_average_smoother(x, y, frac=0.28 if len(x) >= 90 else 0.34)
        ax.plot(x_smooth, y_smooth, color="#111111", linewidth=2.0)
        ax.set_title(
            f"{pair['dataset_label']} | {pair['metric_family_label']} | {pair['preprocess_label']}",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel(METRIC_LABELS[FIXED_SCATTER_METRIC], fontsize=10)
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
            fontsize=9.2,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#888888"},
        )
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    fig.suptitle("Michelson Contrast vs L4 Robustness Gain under Boundary and Interior IoU", fontsize=15, fontweight="bold")
    fig.savefig(SCATTER_DUAL_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(SCATTER_DUAL_SVG, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_summary(corr_df: pd.DataFrame, pairs: pd.DataFrame) -> None:
    lines = [
        "# Texture Strength vs L4 Robustness Gain under Boundary and Interior IoU",
        "",
        "Settings:",
        "- Architecture: U-Net (dim1 preprocessing benchmark)",
        "- Metric base: average L4 Drop% reduction over RGB, computed on the seed 42 test split",
        "- L4 suite: gaussian_l4, sp_l4, poisson_l4, blur_l4, bc_l4",
        "- Positive gain means lower average L4 drop than RGB baseline",
        "- Texture x-axis fixed to Michelson contrast",
        "- Correlation: Spearman rho with Benjamini-Hochberg FDR within each metric family and dataset",
        "",
        "Selected panels:",
        "",
    ]
    for _, row in pairs.iterrows():
        lines.append(
            f"- {row['metric_family_label']} | {row['dataset_label']}: "
            f"{row['preprocess_label']} gain, rho={row['rho']:+.3f}, p={row['p_value']:.3g}, "
            f"q={row['q_value']:.3g}, n={int(row['n_images'])}."
        )
    SUMMARY_DUAL_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    texture_df = build_texture_table()
    per_image_df = build_per_image_dual_table()
    gain_df = build_gain_table(per_image_df)
    merged = texture_df.merge(gain_df, on=["dataset_key", "dataset_label", "image_name"], how="inner")
    corr_df = build_correlation_table(merged)
    pairs = choose_top_pairs(corr_df)
    draw_top_scatter_dual(merged, pairs)
    save_summary(corr_df, pairs)

    print(PER_IMAGE_DUAL_CSV)
    print(GAIN_DUAL_CSV)
    print(CORR_DUAL_CSV)
    print(SUMMARY_DUAL_MD)
    print(SCATTER_DUAL_PNG)
    print(SCATTER_DUAL_SVG)


if __name__ == "__main__":
    main()
