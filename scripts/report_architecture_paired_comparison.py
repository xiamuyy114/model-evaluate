"""Generate paired U-Net vs DeepLabV3+ comparison tables for shared seeds."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_ROOT = ROOT / "results" / "summaries"
OUT_MD = SUMMARY_ROOT / "paper_architecture_paired_comparison.md"
OUT_CSV = SUMMARY_ROOT / "paper_architecture_paired_comparison.csv"
SHARED_SEEDS = {42, 2024, 12345, 7, 123}


def main() -> None:
    configs = [
        {
            "dataset": "316L",
            "unet_task": "dim1_316l_preprocess",
            "dlv3_task": "dim2_316l_architecture",
        },
        {
            "dataset": "Ti alloy",
            "unet_task": "dim1_tio_preprocess",
            "dlv3_task": "dim2_tio_architecture",
        },
    ]

    rows: list[dict[str, str | float]] = []
    for config in configs:
        rows.append(build_clean_row(config["dataset"], config["unet_task"], config["dlv3_task"]))
        rows.append(build_degraded_row(config["dataset"], config["unet_task"], config["dlv3_task"]))

    write_csv(rows, OUT_CSV)
    write_markdown(rows, OUT_MD)
    print(OUT_MD)
    print(OUT_CSV)


def build_clean_row(dataset: str, unet_task: str, dlv3_task: str) -> dict[str, str | float]:
    unet = read_summary(unet_task, "clean_summary.csv")
    dlv3 = read_summary(dlv3_task, "clean_summary.csv")
    unet_vals = seed_level_clean_means(unet)
    dlv3_vals = seed_level_clean_means(dlv3)
    p_value = paired_wilcoxon(unet_vals, dlv3_vals)
    return {
        "dataset": dataset,
        "condition": "干净",
        "metric": "boundary IoU",
        "unet_miou": mean(unet_vals),
        "dlv3_miou": mean(dlv3_vals),
        "diff": mean(unet_vals) - mean(dlv3_vals),
        "p_value": p_value,
        "n_pairs": len(unet_vals),
    }


def build_degraded_row(dataset: str, unet_task: str, dlv3_task: str) -> dict[str, str | float]:
    unet_vals = seed_level_degraded_means(read_summary(unet_task, "degraded_summary.csv"))
    dlv3_vals = seed_level_degraded_means(read_summary(dlv3_task, "degraded_summary.csv"))
    p_value = paired_wilcoxon(unet_vals, dlv3_vals)
    return {
        "dataset": dataset,
        "condition": "平均退化",
        "metric": "boundary IoU",
        "unet_miou": mean(unet_vals),
        "dlv3_miou": mean(dlv3_vals),
        "diff": mean(unet_vals) - mean(dlv3_vals),
        "p_value": p_value,
        "n_pairs": len(unet_vals),
    }


def seed_level_clean_means(rows: list[dict[str, str]]) -> list[float]:
    buckets: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        seed = int(row["seed"])
        if seed not in SHARED_SEEDS:
            continue
        buckets[seed].append(float(row["boundary_miou"]))
    return [mean(buckets[seed]) for seed in sorted(SHARED_SEEDS) if seed in buckets]


def seed_level_degraded_means(rows: list[dict[str, str]]) -> list[float]:
    buckets: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        seed = int(row["seed"])
        if seed not in SHARED_SEEDS:
            continue
        buckets[seed].append(float(row["boundary_miou"]))
    return [mean(buckets[seed]) for seed in sorted(SHARED_SEEDS) if seed in buckets]


def paired_wilcoxon(unet_vals: list[float], dlv3_vals: list[float]) -> float:
    _stat, p_value = stats.wilcoxon(unet_vals, dlv3_vals, alternative="two-sided")
    return float(p_value)


def read_summary(task: str, filename: str) -> list[dict[str, str]]:
    path = SUMMARY_ROOT / task / filename
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(rows: list[dict[str, str | float]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["dataset", "condition", "metric", "unet_miou", "dlv3_miou", "diff", "p_value", "n_pairs"],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict[str, str | float]], path: Path) -> None:
    lines = [
        "**表7 U-Net vs DeepLabV3+ 的配对比较（共享 5 种子，boundary IoU）**",
        "",
        "| 数据集 | 条件 | U-Net IoU | DLV3+ IoU | 差异 | 显著性检验 p |",
        "|--------|------|-----------|-----------|------|--------------|",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['condition']} | {float(row['unet_miou']):.4f} | "
            f"{float(row['dlv3_miou']):.4f} | {format_diff(float(row['diff']))} | {format_p(float(row['p_value']))} |"
        )
    lines.extend(
        [
            "",
            "注：显著性检验改为与前文一致的非参数配对检验，采用共享 5 个 seed 下的双侧 Wilcoxon signed-rank test。",
            "其中 clean 条件先在每个 seed 内对 7 个预处理的 boundary IoU 求平均；平均退化条件则在每个 seed 内对 7 个预处理 × 20 个退化条件的 boundary IoU 求平均，再以 5 个 shared seeds 作为配对单元进行检验。",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def format_diff(value: float) -> str:
    return f"{value:+.4f}"


def format_p(value: float) -> str:
    if value < 1e-4:
        return "< 0.0001"
    return f"{value:.3f}"


if __name__ == "__main__":
    main()
