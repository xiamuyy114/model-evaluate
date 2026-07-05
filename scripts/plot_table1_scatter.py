"""Plot Table 1 clean-condition mIoU scatter figures from the paper draft."""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "figures" / "table1"


@dataclass(frozen=True)
class TableRow:
    strategy: str
    combo: str
    mean: float
    std: float


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Table 1 scatter figures.")
    parser.add_argument("--paper", required=True, help="Path to the markdown paper draft.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    paper_path = Path(args.paper)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = parse_table1(paper_path)
    write_rows_csv(rows, output_dir / "table1_clean_miou.csv")

    plot_faceted_error_scatter(rows, output_dir / "table1_clean_miou_scatter_panels.png")
    plot_overlay_by_dataset(rows, output_dir / "table1_clean_miou_dataset_overlay.png")
    plot_mean_std_scatter(rows, output_dir / "table1_clean_miou_mean_vs_std.png")
    plot_zoom_without_rgb_outlier(rows, output_dir / "table1_clean_miou_zoom_no_dlv3_tio_rgb.png")

    print(f"wrote {output_dir}")


def parse_table1(path: Path) -> list[TableRow]:
    lines = path.read_text(encoding="utf-8").splitlines()
    header_index = None
    for index, line in enumerate(lines):
        if line.startswith("|") and "U-Net 316L" in line and "DLV3+ TIO" in line:
            header_index = index
            break
    if header_index is None:
        raise RuntimeError(f"Could not find Table 1 header in {path}")

    header = split_markdown_row(lines[header_index])
    data_lines: list[str] = []
    for line in lines[header_index + 2 :]:
        if not line.startswith("|"):
            break
        cells = split_markdown_row(line)
        if cells and "Friedman" in cells[0]:
            break
        data_lines.append(line)

    rows: list[TableRow] = []
    for line in data_lines:
        cells = split_markdown_row(line)
        if len(cells) != len(header):
            raise RuntimeError(f"Unexpected Table 1 row shape: {line}")
        strategy = clean_markdown(cells[0])
        for column, value in zip(header[1:], cells[1:]):
            mean, std = parse_mean_std(value)
            rows.append(TableRow(strategy=strategy, combo=clean_markdown(column), mean=mean, std=std))
    return rows


def split_markdown_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def clean_markdown(value: str) -> str:
    return value.replace("**", "").strip()


def parse_mean_std(value: str) -> tuple[float, float]:
    normalized = clean_markdown(value).replace("\u00b1", "+/-")
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*\+/-\s*([0-9]+(?:\.[0-9]+)?)", normalized)
    if not match:
        raise RuntimeError(f"Could not parse mean/std value: {value}")
    return float(match.group(1)), float(match.group(2))


def write_rows_csv(rows: list[TableRow], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["strategy", "combo", "mean", "std"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"strategy": row.strategy, "combo": row.combo, "mean": row.mean, "std": row.std})


def plot_faceted_error_scatter(rows: list[TableRow], path: Path) -> None:
    combos = ["U-Net 316L", "U-Net TIO", "DLV3+ 316L", "DLV3+ TIO"]
    strategies = ordered_strategies(rows)
    colors = strategy_colors(strategies)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), constrained_layout=True)
    fig.suptitle("Table 1 clean mIoU by input strategy", fontsize=14)

    for axis, combo in zip(axes.ravel(), combos):
        combo_rows = [row for row in rows if row.combo == combo]
        by_strategy = {row.strategy: row for row in combo_rows}
        x_values = range(len(strategies))
        means = [by_strategy[strategy].mean for strategy in strategies]
        stds = [by_strategy[strategy].std for strategy in strategies]
        axis.errorbar(
            x_values,
            means,
            yerr=stds,
            fmt="none",
            ecolor="#6b7280",
            elinewidth=1.1,
            capsize=3,
            zorder=1,
        )
        axis.scatter(
            x_values,
            means,
            s=58,
            c=[colors[strategy] for strategy in strategies],
            edgecolor="#111827",
            linewidth=0.55,
            zorder=2,
        )
        axis.set_title(combo)
        axis.set_ylabel("mIoU")
        axis.grid(axis="y", color="#e5e7eb", linewidth=0.8)
        axis.set_xticks(list(x_values))
        axis.set_xticklabels(strategies, rotation=35, ha="right")
        pad = max(max(stds) * 2.0, 0.004)
        axis.set_ylim(min(means) - pad, max(means) + pad)

    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_overlay_by_dataset(rows: list[TableRow], path: Path) -> None:
    strategies = ordered_strategies(rows)
    x_values = list(range(len(strategies)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    fig.suptitle("Architecture comparison within each dataset", fontsize=14)

    datasets = [
        ("316L", ["U-Net 316L", "DLV3+ 316L"]),
        ("TIO", ["U-Net TIO", "DLV3+ TIO"]),
    ]
    markers = {"U-Net": "o", "DLV3+": "s"}
    palette = {"U-Net": "#2563eb", "DLV3+": "#dc2626"}

    for axis, (dataset, combos) in zip(axes, datasets):
        for combo in combos:
            label = combo.replace(f" {dataset}", "")
            combo_rows = {row.strategy: row for row in rows if row.combo == combo}
            y_values = [combo_rows[strategy].mean for strategy in strategies]
            y_errors = [combo_rows[strategy].std for strategy in strategies]
            axis.errorbar(
                x_values,
                y_values,
                yerr=y_errors,
                fmt=markers[label],
                color=palette[label],
                markeredgecolor="#111827",
                markeredgewidth=0.5,
                markersize=6.5,
                capsize=3,
                linewidth=1.0,
                label=label,
            )
        axis.set_title(dataset)
        axis.set_ylabel("mIoU")
        axis.grid(axis="y", color="#e5e7eb", linewidth=0.8)
        axis.set_xticks(x_values)
        axis.set_xticklabels(strategies, rotation=35, ha="right")
        axis.legend(frameon=False)

    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_mean_std_scatter(rows: list[TableRow], path: Path) -> None:
    strategies = ordered_strategies(rows)
    colors = strategy_colors(strategies)
    markers = {
        "U-Net 316L": "o",
        "U-Net TIO": "s",
        "DLV3+ 316L": "^",
        "DLV3+ TIO": "D",
    }

    fig, axis = plt.subplots(figsize=(9.5, 6.2), constrained_layout=True)
    for combo, marker in markers.items():
        combo_rows = [row for row in rows if row.combo == combo]
        axis.scatter(
            [row.mean for row in combo_rows],
            [row.std for row in combo_rows],
            s=68,
            marker=marker,
            c=[colors[row.strategy] for row in combo_rows],
            edgecolor="#111827",
            linewidth=0.55,
            label=combo,
        )
    for row in rows:
        if row.combo == "DLV3+ TIO" and row.strategy == "RGB":
            axis.annotate("RGB outlier", (row.mean, row.std), xytext=(5, 5), textcoords="offset points", fontsize=8)

    axis.set_title("Mean mIoU vs seed-to-seed standard deviation")
    axis.set_xlabel("mean mIoU")
    axis.set_ylabel("std")
    axis.grid(color="#e5e7eb", linewidth=0.8)
    axis.legend(frameon=False, loc="best")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_zoom_without_rgb_outlier(rows: list[TableRow], path: Path) -> None:
    filtered = [
        row
        for row in rows
        if not (row.combo == "DLV3+ TIO" and row.strategy == "RGB")
    ]
    strategies = ordered_strategies(rows)
    x_values = list(range(len(strategies)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    fig.suptitle("Clean mIoU zoomed view (excluding DLV3+ TIO RGB outlier)", fontsize=14)

    datasets = [
        ("316L", ["U-Net 316L", "DLV3+ 316L"]),
        ("TIO", ["U-Net TIO", "DLV3+ TIO"]),
    ]
    markers = {"U-Net": "o", "DLV3+": "s"}
    colors = {"U-Net": "#2563eb", "DLV3+": "#dc2626"}
    offsets = {"U-Net": -0.11, "DLV3+": 0.11}

    for axis, (dataset, combos) in zip(axes, datasets):
        panel_values: list[float] = []
        panel_stds: list[float] = []
        for combo in combos:
            label = combo.replace(f" {dataset}", "")
            combo_rows = {row.strategy: row for row in filtered if row.combo == combo}
            xs: list[float] = []
            means: list[float] = []
            stds: list[float] = []
            for idx, strategy in enumerate(strategies):
                row = combo_rows.get(strategy)
                if row is None:
                    continue
                xs.append(idx + offsets[label])
                means.append(row.mean)
                stds.append(row.std)
            panel_values.extend(means)
            panel_stds.extend(stds)
            axis.errorbar(
                xs,
                means,
                yerr=stds,
                fmt=markers[label],
                color=colors[label],
                markeredgecolor="#111827",
                markeredgewidth=0.5,
                markersize=6.2,
                capsize=3,
                linestyle="none",
                label=label,
            )

        axis.set_title(dataset)
        axis.set_ylabel("mIoU")
        axis.set_xticks(x_values)
        axis.set_xticklabels(strategies, rotation=30, ha="right")
        axis.grid(axis="y", color="#e5e7eb", linewidth=0.8)
        axis.legend(frameon=False)
        if panel_values:
            pad = max(max(panel_stds) * 2.0, 0.004)
            axis.set_ylim(min(panel_values) - pad, max(panel_values) + pad)

    fig.savefig(path, dpi=300)
    plt.close(fig)


def ordered_strategies(rows: list[TableRow]) -> list[str]:
    order = ["RGB", "Sobel", "Canny", "Gabor", "Sobel+Gabor", "CLAHE", "LBP"]
    available = {row.strategy for row in rows}
    return [strategy for strategy in order if strategy in available]


def strategy_colors(strategies: list[str]) -> dict[str, str]:
    palette = ["#2563eb", "#16a34a", "#dc2626", "#9333ea", "#0891b2", "#ca8a04", "#db2777"]
    return {strategy: palette[index % len(palette)] for index, strategy in enumerate(strategies)}


if __name__ == "__main__":
    main()
