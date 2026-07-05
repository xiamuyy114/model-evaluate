from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = Path(os.environ.get("SEGTRUE_PROJECT_ROOT", PROJECT_ROOT))
SUMMARY_ROOT = Path(os.environ.get("SEGTRUE_SUMMARIES", PROJECT_ROOT / "results" / "summaries"))
OUT_DIR = PROJECT_ROOT / "results" / "paper_figures_v2" / "texture_drop_vs_strength"

TEXTURE_CSV = SUMMARY_ROOT / "texture_metrics_seed42_test.csv"
PER_IMAGE_DUAL_CSV = SUMMARY_ROOT / "texture_l4_robustness_per_image_seed42_dual_metric.csv"
SUMMARY_CSV = OUT_DIR / "drop_vs_strength_correlation_summary.csv"
SUMMARY_MD = OUT_DIR / "README.md"
SELECTED_PNG = OUT_DIR / "selected_same_preprocess_dual_metric_drop_vs_michelson.png"
SELECTED_SVG = OUT_DIR / "selected_same_preprocess_dual_metric_drop_vs_michelson.svg"
FIXED_SUMMARY_PREPROCESSES = ["rgb", "sobel_gabor", "lbp"]

PREPROCESS_ORDER = ["rgb", "sobel", "canny", "gabor", "sobel_gabor", "clahe", "lbp"]
PREPROCESS_LABELS = {
    "rgb": "RGB",
    "sobel": "Sobel",
    "canny": "Canny",
    "gabor": "Gabor",
    "sobel_gabor": "Sobel+Gabor",
    "clahe": "CLAHE",
    "lbp": "LBP",
}
DATASETS = {
    "316l": {"label": "316L", "color": "#3d6f8f"},
    "tio": {"label": "Ti alloy", "color": "#ba6b2f"},
}
X_METRIC = "michelson"
X_LABEL = "Michelson contrast"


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


def load_data() -> pd.DataFrame:
    texture_df = pd.read_csv(TEXTURE_CSV)
    per_image_df = pd.read_csv(PER_IMAGE_DUAL_CSV)
    avg_drop = (
        per_image_df.groupby(["dataset_key", "dataset_label", "image_name", "preprocess", "preprocess_label"], as_index=False)[
            ["boundary_l4_drop_pct", "interior_l4_drop_pct"]
        ]
        .mean()
        .rename(
            columns={
                "boundary_l4_drop_pct": "avg_boundary_drop_pct",
                "interior_l4_drop_pct": "avg_interior_drop_pct",
            }
        )
    )
    return texture_df.merge(avg_drop, on=["dataset_key", "dataset_label", "image_name"], how="inner")


def compute_correlations(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset_key, payload in DATASETS.items():
        subset = df[df["dataset_key"] == dataset_key]
        for preprocess in PREPROCESS_ORDER:
            cur = subset[subset["preprocess"] == preprocess]
            rho_b, p_b = spearmanr(cur[X_METRIC], cur["avg_boundary_drop_pct"])
            rho_i, p_i = spearmanr(cur[X_METRIC], cur["avg_interior_drop_pct"])
            rows.append(
                {
                    "dataset_key": dataset_key,
                    "dataset_label": payload["label"],
                    "preprocess": preprocess,
                    "preprocess_label": PREPROCESS_LABELS[preprocess],
                    "n_images": int(len(cur)),
                    "boundary_rho": float(rho_b),
                    "boundary_p": float(p_b),
                    "interior_rho": float(rho_i),
                    "interior_p": float(p_i),
                    "combined_abs_rho": float(abs(rho_b) + abs(rho_i)),
                }
            )
    corr_df = pd.DataFrame(rows).sort_values(["dataset_key", "combined_abs_rho"], ascending=[True, False]).reset_index(drop=True)
    corr_df.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")
    return corr_df


def choose_same_preprocess(corr_df: pd.DataFrame) -> dict[str, str]:
    chosen: dict[str, str] = {}
    for dataset_key in DATASETS:
        subset = corr_df[corr_df["dataset_key"] == dataset_key].sort_values(
            ["combined_abs_rho", "boundary_p", "interior_p"], ascending=[False, True, True]
        )
        chosen[dataset_key] = str(subset.iloc[0]["preprocess"])
    return chosen


def ensure_out_dir() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_dual_lines(
    ax: plt.Axes,
    cur: pd.DataFrame,
    dataset_key: str,
    preprocess: str,
    y_limits: tuple[float, float] | None = None,
) -> None:
    x = cur[X_METRIC].to_numpy(dtype=np.float64)
    y_boundary = cur["avg_boundary_drop_pct"].to_numpy(dtype=np.float64)
    y_interior = cur["avg_interior_drop_pct"].to_numpy(dtype=np.float64)
    color = DATASETS[dataset_key]["color"]

    ax.scatter(x, y_boundary, s=26, alpha=0.35, color=color, edgecolors="white", linewidth=0.35, label="Boundary points")
    ax.scatter(x, y_interior, s=24, alpha=0.25, color="#222222", edgecolors="white", linewidth=0.30, label="Interior points")

    xb, yb = moving_average_smoother(x, y_boundary, frac=0.30 if len(x) >= 90 else 0.36)
    xi, yi = moving_average_smoother(x, y_interior, frac=0.30 if len(x) >= 90 else 0.36)
    ax.plot(xb, yb, color=color, linewidth=2.2, label="Boundary drop")
    ax.plot(xi, yi, color="#111111", linewidth=2.0, linestyle="--", label="Interior drop")

    x_pad = 0.04 * max(x.max() - x.min(), 1e-8)
    ax.set_xlim(x.min() - x_pad, x.max() + x_pad)
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    ax.grid(alpha=0.22, linewidth=0.7)
    ax.set_xlabel(X_LABEL, fontsize=10)
    ax.set_ylabel("Average L4 Drop (%)", fontsize=10)
    ax.set_title(f"{DATASETS[dataset_key]['label']} | {PREPROCESS_LABELS[preprocess]}", fontsize=11, fontweight="bold")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def plot_selected_summary(df: pd.DataFrame, corr_df: pd.DataFrame, chosen: dict[str, str]) -> None:
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "figure.dpi": 200})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), constrained_layout=True)

    for ax, dataset_key in zip(axes, ["316l", "tio"]):
        preprocess = chosen[dataset_key]
        cur = df[(df["dataset_key"] == dataset_key) & (df["preprocess"] == preprocess)].copy()
        y_all = np.concatenate([cur["avg_boundary_drop_pct"].to_numpy(), cur["avg_interior_drop_pct"].to_numpy()])
        y_pad = 0.08 * max(y_all.max() - y_all.min(), 1.0)
        plot_dual_lines(ax, cur, dataset_key, preprocess, (y_all.min() - y_pad, y_all.max() + y_pad))
        row = corr_df[(corr_df["dataset_key"] == dataset_key) & (corr_df["preprocess"] == preprocess)].iloc[0]
        ax.text(
            0.03,
            0.97,
            f"Boundary rho={row['boundary_rho']:+.2f}\nInterior rho={row['interior_rho']:+.2f}\nn={int(row['n_images'])}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.4,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#888888"},
        )
    fig.savefig(SELECTED_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(SELECTED_SVG, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fixed_preprocess_summary(df: pd.DataFrame, corr_df: pd.DataFrame, preprocess: str) -> tuple[Path, Path]:
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "figure.dpi": 200})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), constrained_layout=True)

    for ax, dataset_key in zip(axes, ["316l", "tio"]):
        cur = df[(df["dataset_key"] == dataset_key) & (df["preprocess"] == preprocess)].copy()
        y_all = np.concatenate([cur["avg_boundary_drop_pct"].to_numpy(), cur["avg_interior_drop_pct"].to_numpy()])
        y_pad = 0.08 * max(y_all.max() - y_all.min(), 1.0)
        plot_dual_lines(ax, cur, dataset_key, preprocess, (y_all.min() - y_pad, y_all.max() + y_pad))
        row = corr_df[(corr_df["dataset_key"] == dataset_key) & (corr_df["preprocess"] == preprocess)].iloc[0]
        ax.text(
            0.03,
            0.97,
            f"Boundary rho={row['boundary_rho']:+.2f}\nInterior rho={row['interior_rho']:+.2f}\nn={int(row['n_images'])}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.4,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#888888"},
        )

    out_png = OUT_DIR / f"fixed_{preprocess}_dual_metric_drop_vs_michelson.png"
    out_svg = OUT_DIR / f"fixed_{preprocess}_dual_metric_drop_vs_michelson.svg"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_svg, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_png, out_svg


def plot_dataset_contact_sheet(df: pd.DataFrame, dataset_key: str) -> tuple[Path, Path]:
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "figure.dpi": 200})
    fig, axes = plt.subplots(2, 4, figsize=(15.8, 7.4), constrained_layout=True)
    axes_flat = axes.ravel()
    subset = df[df["dataset_key"] == dataset_key].copy()
    y_all = np.concatenate([subset["avg_boundary_drop_pct"].to_numpy(), subset["avg_interior_drop_pct"].to_numpy()])
    y_pad = 0.08 * max(y_all.max() - y_all.min(), 1.0)
    y_limits = (y_all.min() - y_pad, y_all.max() + y_pad)

    handles = labels = None
    for ax, preprocess in zip(axes_flat, PREPROCESS_ORDER):
        cur = subset[subset["preprocess"] == preprocess].copy()
        plot_dual_lines(ax, cur, dataset_key, preprocess, y_limits)
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()
    axes_flat[-1].axis("off")
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"{DATASETS[dataset_key]['label']}: all preprocesses, Boundary vs Interior average L4 drop", fontsize=15, fontweight="bold")

    out_png = OUT_DIR / f"all_preprocess_{dataset_key}_dual_metric_drop_vs_michelson.png"
    out_svg = OUT_DIR / f"all_preprocess_{dataset_key}_dual_metric_drop_vs_michelson.svg"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_svg, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_png, out_svg


def plot_individual_panels(df: pd.DataFrame, corr_df: pd.DataFrame) -> list[Path]:
    outputs: list[Path] = []
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "figure.dpi": 200})
    for dataset_key in DATASETS:
        subset = df[df["dataset_key"] == dataset_key].copy()
        y_all = np.concatenate([subset["avg_boundary_drop_pct"].to_numpy(), subset["avg_interior_drop_pct"].to_numpy()])
        y_pad = 0.08 * max(y_all.max() - y_all.min(), 1.0)
        y_limits = (y_all.min() - y_pad, y_all.max() + y_pad)
        for preprocess in PREPROCESS_ORDER:
            fig, ax = plt.subplots(figsize=(5.6, 4.1), constrained_layout=True)
            cur = subset[subset["preprocess"] == preprocess].copy()
            plot_dual_lines(ax, cur, dataset_key, preprocess, y_limits)
            row = corr_df[(corr_df["dataset_key"] == dataset_key) & (corr_df["preprocess"] == preprocess)].iloc[0]
            ax.text(
                0.03,
                0.97,
                f"Boundary rho={row['boundary_rho']:+.2f}\nInterior rho={row['interior_rho']:+.2f}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=9.0,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#888888"},
            )
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles[-2:], labels[-2:], loc="lower right", frameon=False, fontsize=8.5)
            out_png = OUT_DIR / f"{dataset_key}_{preprocess}_dual_metric_drop_vs_michelson.png"
            fig.savefig(out_png, dpi=300, bbox_inches="tight")
            plt.close(fig)
            outputs.append(out_png)
    return outputs


def write_summary(corr_df: pd.DataFrame, chosen: dict[str, str]) -> None:
    lines = [
        "# Texture Strength vs Average L4 Drop",
        "",
        "Assumptions:",
        "- x-axis fixed to Michelson contrast as the texture-strength proxy.",
        "- y-axis is average L4 Drop% over the five corruption types.",
        "- Boundary and interior curves are shown on the same axes for each preprocess.",
        "- The selected same-preprocess summary chooses the preprocess with the largest combined |rho_boundary| + |rho_interior| in each dataset.",
        "",
        "Chosen preprocesses for the summary figure:",
        "",
    ]
    for dataset_key in ["316l", "tio"]:
        row = corr_df[(corr_df["dataset_key"] == dataset_key) & (corr_df["preprocess"] == chosen[dataset_key])].iloc[0]
        lines.append(
            f"- {row['dataset_label']}: {row['preprocess_label']} "
            f"(boundary rho={row['boundary_rho']:+.3f}, interior rho={row['interior_rho']:+.3f}, combined={row['combined_abs_rho']:.3f})"
        )
    lines.extend(["", "Fixed same-preprocess figures generated for:", ""])
    for preprocess in FIXED_SUMMARY_PREPROCESSES:
        lines.append(f"- {PREPROCESS_LABELS[preprocess]}")
    lines.extend(["", "Top correlations:", ""])
    lines.append("| Dataset | Preprocess | Boundary rho | Interior rho | Combined |")
    lines.append("|---|---|---:|---:|---:|")
    for dataset_key in ["316l", "tio"]:
        subset = corr_df[corr_df["dataset_key"] == dataset_key].sort_values("combined_abs_rho", ascending=False)
        for _, row in subset.iterrows():
            lines.append(
                f"| {row['dataset_label']} | {row['preprocess_label']} | "
                f"{row['boundary_rho']:+.3f} | {row['interior_rho']:+.3f} | {row['combined_abs_rho']:.3f} |"
            )
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_out_dir()
    df = load_data()
    corr_df = compute_correlations(df)
    chosen = choose_same_preprocess(corr_df)
    plot_selected_summary(df, corr_df, chosen)
    for preprocess in FIXED_SUMMARY_PREPROCESSES:
        plot_fixed_preprocess_summary(df, corr_df, preprocess)
    plot_dataset_contact_sheet(df, "316l")
    plot_dataset_contact_sheet(df, "tio")
    plot_individual_panels(df, corr_df)
    write_summary(corr_df, chosen)
    print(SELECTED_PNG)
    print(SELECTED_SVG)
    print(SUMMARY_CSV)
    print(SUMMARY_MD)
    print(OUT_DIR)


if __name__ == "__main__":
    main()
