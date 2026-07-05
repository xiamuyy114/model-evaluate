"""Plot grain-statistic degradation trends from aggregated SEG-true summaries."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_ROOT = PROJECT_ROOT / "results" / "summaries"
OUTPUT_DIR = PROJECT_ROOT / "results" / "figures" / "grain_degradation_trends"

TASKS = (
    "dim1_316l_preprocess",
    "dim1_tio_preprocess",
    "dim2_316l_architecture",
    "dim2_tio_architecture",
)

DEGRADATION_LEVELS = {
    "gaussian": ("gaussian_l1", "gaussian_l2", "gaussian_l3", "gaussian_l4"),
    "salt_pepper": ("sp_l1", "sp_l2", "sp_l3", "sp_l4"),
    "poisson": ("poisson_l1", "poisson_l2", "poisson_l3", "poisson_l4"),
    "blur": ("blur_l1", "blur_l2", "blur_l3", "blur_l4"),
    "brightness_contrast": ("bc_l1", "bc_l2", "bc_l3", "bc_l4"),
}

DEGRADATION_LABELS = {
    "gaussian": "Gaussian noise",
    "salt_pepper": "Salt-and-pepper noise",
    "poisson": "Poisson noise",
    "blur": "Gaussian blur",
    "brightness_contrast": "Brightness/contrast",
}

METRICS = (
    ("count_err_mean", "Count error (%)"),
    ("area_err_mean", "Mean area error (%)"),
    ("diam_err_mean", "Mean ECD error (%)"),
)

PREPROCESS_LABELS = {
    "rgb": "RGB",
    "sobel": "Sobel",
    "canny": "Canny",
    "gabor": "Gabor",
    "sobel_gabor": "Sobel+Gabor",
    "clahe": "CLAHE",
    "lbp": "LBP",
}

PREPROCESS_ORDER = tuple(PREPROCESS_LABELS)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    for task in TASKS:
        csv_path = SUMMARY_ROOT / task / "grain_summary_mean_std.csv"
        if not csv_path.exists():
            print(f"skip missing {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        for degradation in DEGRADATION_LEVELS:
            figure_path = plot_task_degradation(df, task, degradation)
            generated.append(figure_path)

    write_index(generated)
    print(f"generated={len(generated)}")
    print(f"output_dir={OUTPUT_DIR}")


def plot_task_degradation(df: pd.DataFrame, task: str, degradation: str) -> Path:
    levels = DEGRADATION_LEVELS[degradation]
    subset = df[(df["degradation"] == degradation) & (df["condition"].isin(levels))].copy()
    if subset.empty:
        raise RuntimeError(f"No rows found for {task} {degradation}")

    subset["level"] = subset["condition"].map({name: idx + 1 for idx, name in enumerate(levels)})
    dataset = str(subset["dataset"].iloc[0])
    architecture = str(subset["architecture"].iloc[0])

    fig, axes = plt.subplots(1, len(METRICS), figsize=(15, 4.8), sharex=True)
    for ax, (metric_key, metric_label) in zip(axes, METRICS):
        for preprocess in PREPROCESS_ORDER:
            rows = subset[subset["preprocess"] == preprocess].sort_values("level")
            if rows.empty:
                continue
            ax.plot(
                rows["level"],
                rows[metric_key],
                marker="o",
                linewidth=1.8,
                markersize=4,
                label=PREPROCESS_LABELS[preprocess],
            )
        ax.set_title(metric_label)
        ax.set_xlabel("Degradation level")
        ax.set_ylabel("Error (%)")
        ax.set_xticks([1, 2, 3, 4])
        ax.grid(True, alpha=0.25, linewidth=0.8)
        ax.set_ylim(bottom=0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=7,
        frameon=False,
        bbox_to_anchor=(0.5, -0.03),
    )
    fig.suptitle(
        f"{dataset} | {architecture} | {DEGRADATION_LABELS[degradation]}",
        fontsize=13,
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))

    out_path = OUTPUT_DIR / f"{task}_{degradation}_grain_trends.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_index(paths: list[Path]) -> None:
    lines = [
        "# Grain Degradation Trend Figures",
        "",
        "Each figure uses `grain_summary_mean_std.csv` and plots L1-L4 trends for count, area, and equivalent circular diameter (ECD) errors.",
        "",
    ]
    for path in sorted(paths):
        rel = path.relative_to(PROJECT_ROOT)
        lines.append(f"- `{rel.as_posix()}`")
    (OUTPUT_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
