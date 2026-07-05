"""Generate appendix statistical test tables for the boundary-IoU manuscript."""

from __future__ import annotations

import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_ROOT = ROOT / "results" / "summaries"
OUT_MD = SUMMARY_ROOT / "appendix_stats_tables.md"
OUT_CSV_B1 = SUMMARY_ROOT / "appendix_table_b1_clean_stats.csv"
OUT_CSV_B2 = SUMMARY_ROOT / "appendix_table_b2_drop_stats.csv"
OUT_CSV_B3 = SUMMARY_ROOT / "appendix_table_b3_tio_unet_posthoc.csv"
PREPROCESS_ORDER = ["rgb", "sobel", "canny", "gabor", "sobel_gabor", "clahe", "lbp"]


def main() -> None:
    configs = [
        ("316L", "U-Net", "dim1_316l_preprocess", "unet_r34"),
        ("316L", "DLV3+", "dim2_316l_architecture", "deeplabv3plus_r34"),
        ("Ti alloy", "U-Net", "dim1_tio_preprocess", "unet_r34"),
        ("Ti alloy", "DLV3+", "dim2_tio_architecture", "deeplabv3plus_r34"),
    ]

    clean_rows: list[dict[str, object]] = []
    drop_rows: list[dict[str, object]] = []
    for dataset, architecture, task, arch_key in configs:
        clean_rows.append(compute_clean_row(dataset, architecture, task, arch_key))
        drop_rows.append(compute_drop_row(dataset, architecture, task, arch_key))
    posthoc_rows = compute_tio_unet_posthoc()

    write_csv(clean_rows, OUT_CSV_B1)
    write_csv(drop_rows, OUT_CSV_B2)
    write_csv(posthoc_rows, OUT_CSV_B3)
    write_markdown(clean_rows, drop_rows, posthoc_rows, OUT_MD)
    print(OUT_MD)
    print(OUT_CSV_B1)
    print(OUT_CSV_B2)
    print(OUT_CSV_B3)


def compute_clean_row(dataset: str, architecture: str, task: str, arch_key: str) -> dict[str, object]:
    rows = read_csv(SUMMARY_ROOT / task / "clean_summary.csv")
    subset = [row for row in rows if row["architecture"] == arch_key]

    by_preprocess: dict[str, dict[int, float]] = defaultdict(dict)
    for row in subset:
        by_preprocess[row["preprocess"]][int(row["seed"])] = float(row["boundary_miou"])

    preprocesses = [name for name in PREPROCESS_ORDER if name in by_preprocess]
    common_seeds = sorted(set.intersection(*(set(by_preprocess[name].keys()) for name in preprocesses)))
    groups = [[by_preprocess[name][seed] for seed in common_seeds] for name in preprocesses]

    kw_h, kw_p = stats.kruskal(*groups)
    fr_x2, fr_p = stats.friedmanchisquare(*groups)
    return {
        "dataset": dataset,
        "architecture": architecture,
        "seed_count": len(common_seeds),
        "kw_h": kw_h,
        "kw_p": kw_p,
        "friedman_x2": fr_x2,
        "friedman_p": fr_p,
    }


def compute_drop_row(dataset: str, architecture: str, task: str, arch_key: str) -> dict[str, object]:
    clean_rows = read_csv(SUMMARY_ROOT / task / "clean_summary.csv")
    degraded_rows = read_csv(SUMMARY_ROOT / task / "degraded_summary.csv")

    clean_subset = [row for row in clean_rows if row["architecture"] == arch_key]
    clean_map = {(row["preprocess"], int(row["seed"])): float(row["boundary_miou"]) for row in clean_subset}

    degraded_buckets: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in degraded_rows:
        if row["architecture"] != arch_key:
            continue
        degraded_buckets[(row["preprocess"], int(row["seed"]))].append(float(row["boundary_miou"]))

    drop_by_preprocess: dict[str, dict[int, float]] = defaultdict(dict)
    for (preprocess, seed), clean_value in clean_map.items():
        degraded_values = degraded_buckets.get((preprocess, seed))
        if not degraded_values or clean_value == 0:
            continue
        drop_by_preprocess[preprocess][seed] = (clean_value - float(np.mean(degraded_values))) / clean_value * 100.0

    preprocesses = [name for name in PREPROCESS_ORDER if name in drop_by_preprocess]
    common_seeds = sorted(set.intersection(*(set(drop_by_preprocess[name].keys()) for name in preprocesses)))
    groups = [[drop_by_preprocess[name][seed] for seed in common_seeds] for name in preprocesses]
    fr_x2, fr_p = stats.friedmanchisquare(*groups)
    return {
        "dataset": dataset,
        "architecture": architecture,
        "seed_count": len(common_seeds),
        "friedman_x2": fr_x2,
        "p_value": fr_p,
        "significance": significance_label(fr_p),
    }


def compute_tio_unet_posthoc() -> list[dict[str, object]]:
    clean_rows = read_csv(SUMMARY_ROOT / "dim1_tio_preprocess" / "clean_summary.csv")
    degraded_rows = read_csv(SUMMARY_ROOT / "dim1_tio_preprocess" / "degraded_summary.csv")

    clean_map = {
        (row["preprocess"], int(row["seed"])): float(row["boundary_miou"])
        for row in clean_rows
        if row["architecture"] == "unet_r34"
    }
    degraded_buckets: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in degraded_rows:
        if row["architecture"] != "unet_r34":
            continue
        degraded_buckets[(row["preprocess"], int(row["seed"]))].append(float(row["boundary_miou"]))

    drop_by_preprocess: dict[str, dict[int, float]] = defaultdict(dict)
    for (preprocess, seed), clean_value in clean_map.items():
        degraded_values = degraded_buckets.get((preprocess, seed))
        if not degraded_values or clean_value == 0:
            continue
        drop_by_preprocess[preprocess][seed] = (clean_value - float(np.mean(degraded_values))) / clean_value * 100.0

    preprocesses = [name for name in PREPROCESS_ORDER if name in drop_by_preprocess]
    common_seeds = sorted(set.intersection(*(set(drop_by_preprocess[name].keys()) for name in preprocesses)))
    pairwise_rows: list[dict[str, object]] = []
    raw_ps: list[float] = []

    for left, right in combinations(preprocesses, 2):
        left_values = np.array([drop_by_preprocess[left][seed] for seed in common_seeds], dtype=float)
        right_values = np.array([drop_by_preprocess[right][seed] for seed in common_seeds], dtype=float)
        stat, p_value = stats.wilcoxon(left_values, right_values, alternative="two-sided")
        mean_diff = float(np.mean(left_values - right_values))
        median_diff = float(np.median(left_values - right_values))
        better = left if mean_diff < 0 else right if mean_diff > 0 else "tie"
        pairwise_rows.append(
            {
                "dataset": "Ti alloy",
                "architecture": "U-Net",
                "comparison": f"{left} vs {right}",
                "left_preprocess": left,
                "right_preprocess": right,
                "seed_count": len(common_seeds),
                "left_mean_drop": float(np.mean(left_values)),
                "right_mean_drop": float(np.mean(right_values)),
                "mean_diff_left_minus_right": mean_diff,
                "median_diff_left_minus_right": median_diff,
                "wilcoxon_w": float(stat),
                "raw_p": float(p_value),
                "better_lower_drop": better,
            }
        )
        raw_ps.append(float(p_value))

    holm_qs = holm_adjust(raw_ps)
    for row, holm_q in zip(pairwise_rows, holm_qs):
        row["holm_p"] = holm_q
        row["significance"] = significance_label(holm_q)
    return pairwise_rows


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def significance_label(p_value: float) -> str:
    return "*" if p_value < 0.05 else "n.s."


def holm_adjust(p_values: list[float]) -> list[float]:
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * len(p_values)
    running_max = 0.0
    total = len(p_values)
    for rank, (index, p_value) in enumerate(indexed):
        scaled = (total - rank) * p_value
        running_max = max(running_max, scaled)
        adjusted[index] = min(running_max, 1.0)
    return adjusted


def write_markdown(
    clean_rows: list[dict[str, object]],
    drop_rows: list[dict[str, object]],
    posthoc_rows: list[dict[str, object]],
    path: Path,
) -> None:
    lines = [
        "附录B：统计检验详情",
        "",
        "表B1 干净条件下 boundary IoU 的 Kruskal-Wallis 和 Friedman 检验",
        "",
        "| 数据集 | 架构 | 种子数 | Kruskal-Wallis H | KW p | Friedman χ² | Friedman p |",
        "|--------|------|--------|------------------|------|-------------|------------|",
    ]
    for row in clean_rows:
        lines.append(
            f"| {row['dataset']} | {row['architecture']} | {row['seed_count']} | "
            f"{float(row['kw_h']):.2f} | {float(row['kw_p']):.3f} | "
            f"{float(row['friedman_x2']):.2f} | {float(row['friedman_p']):.3f} |"
        )

    lines.extend(
        [
            "",
            "表B2 退化条件下 boundary-IoU Drop% 的 Friedman 检验",
            "",
            "| 数据集 | 架构 | 种子数 | Friedman χ² | p | 显著性 |",
            "|--------|------|--------|-------------|---|--------|",
        ]
    )
    for row in drop_rows:
        lines.append(
            f"| {row['dataset']} | {row['architecture']} | {row['seed_count']} | "
            f"{float(row['friedman_x2']):.2f} | {float(row['p_value']):.3f} | {row['significance']} |"
        )

    lines.extend(
        [
            "",
            "表B3 Ti alloy + U-Net 在平均退化 boundary-IoU Drop% 上的 Wilcoxon 事后比较（Holm 校正）",
            "",
            "| 比较 | 左侧均值Drop% | 右侧均值Drop% | 均值差(左-右) | Wilcoxon W | raw p | Holm p | 更优(更低Drop%) | 显著性 |",
            "|------|-------------:|-------------:|---------------:|-----------:|------:|-------:|------------------|--------|",
        ]
    )
    for row in sorted(posthoc_rows, key=lambda item: (float(item["holm_p"]), float(item["raw_p"]), str(item["comparison"]))):
        lines.append(
            f"| {row['comparison']} | {float(row['left_mean_drop']):.2f} | {float(row['right_mean_drop']):.2f} | "
            f"{float(row['mean_diff_left_minus_right']):+.2f} | {float(row['wilcoxon_w']):.1f} | "
            f"{float(row['raw_p']):.4f} | {float(row['holm_p']):.4f} | {row['better_lower_drop']} | {row['significance']} |"
        )

    lines.extend(
        [
            "",
            "注：表B1 使用 clean 条件下各预处理在不同 seed 上的 boundary IoU；表B2 使用各预处理在 20 个退化条件上的平均 boundary-IoU Drop%。",
            "表B3 仅对表B2 中达到显著的 Ti alloy + U-Net 组合进行 post-hoc 分析；较低的 Drop% 代表更高鲁棒性。",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
