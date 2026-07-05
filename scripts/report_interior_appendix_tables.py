"""Generate appendix tables for interior-positive IoU supplementary results."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_ROOT = ROOT / "results" / "summaries"
OUT_MD = SUMMARY_ROOT / "appendix_interior_tables.md"
PREPROCESS_ORDER = ["rgb", "sobel", "canny", "gabor", "sobel_gabor", "clahe", "lbp"]
PREPROCESS_LABELS = {
    "rgb": "RGB",
    "sobel": "RGB+Sobel",
    "canny": "RGB+Canny",
    "gabor": "RGB+Gabor",
    "sobel_gabor": "RGB+Sobel+Gabor",
    "clahe": "RGB+CLAHE",
    "lbp": "RGB+LBP",
}
CONFIGS = [
    ("316L", "U-Net", "dim1_316l_preprocess", "unet_r34"),
    ("Ti alloy", "U-Net", "dim1_tio_preprocess", "unet_r34"),
    ("316L", "DLV3+", "dim2_316l_architecture", "deeplabv3plus_r34"),
    ("Ti alloy", "DLV3+", "dim2_tio_architecture", "deeplabv3plus_r34"),
]
SHARED_SEEDS = [42, 2024, 12345, 7, 123]


def main() -> None:
    lines: list[str] = [
        "附录C：interior-positive IoU 补充结果",
        "",
        "**表C1 正常条件下 7 种共有预处理策略的 interior IoU（ResNet34 编码器，仅测试集）**",
        "",
    ]

    for dataset in ["316L", "Ti alloy"]:
        combos = [item for item in CONFIGS if item[0] == dataset]
        header = f"| 预处理策略 | U-Net {dataset} | DLV3+ {dataset} |"
        sep = "|-----------|----------------|----------------|"
        lines.extend([header, sep])
        rows_by_combo = {}
        for _dataset, arch_label, task, arch in combos:
            rows = [row for row in read_csv(SUMMARY_ROOT / task / "clean_summary.csv") if row["architecture"] == arch]
            rows_by_combo[arch_label] = rows
        for preprocess in PREPROCESS_ORDER:
            left = format_mean_std(rows_by_combo["U-Net"], preprocess)
            right = format_mean_std(rows_by_combo["DLV3+"], preprocess)
            lines.append(f"| {PREPROCESS_LABELS[preprocess]} | {left} | {right} |")
        lines.append("")

    lines.extend(
        [
            "**表C2 各退化类型的平均性能下降幅度（L4 级别，所有保留实验平均，interior IoU）**",
            "",
            "| 退化类型 | 全部实验 avg Drop% | 316L avg Drop% | Ti alloy avg Drop% |",
            "|----------|--------------------|----------------|--------------------|",
        ]
    )
    degradation_table = compute_degradation_sensitivity()
    for degradation, all_value, steel_value, ti_value in degradation_table:
        lines.append(f"| {degradation} | {all_value:.2f}% | {steel_value:.2f}% | {ti_value:.2f}% |")

    clean_stats, drop_stats = compute_stats_tables()
    lines.extend(
        [
            "",
            "**表C3 干净条件下 interior IoU 的 Kruskal-Wallis 和 Friedman 检验**",
            "",
            "| 数据集 | 架构 | 种子数 | Kruskal-Wallis H | KW p | Friedman χ² | Friedman p |",
            "|--------|------|--------|------------------|------|-------------|------------|",
        ]
    )
    for row in clean_stats:
        lines.append(
            f"| {row['dataset']} | {row['architecture']} | {row['seed_count']} | "
            f"{row['kw_h']:.2f} | {row['kw_p']:.3f} | {row['friedman_x2']:.2f} | {row['friedman_p']:.3f} |"
        )

    lines.extend(
        [
            "",
            "**表C4 退化条件下 interior-IoU Drop% 的 Friedman 检验**",
            "",
            "| 数据集 | 架构 | 种子数 | Friedman χ² | p | 显著性 |",
            "|--------|------|--------|-------------|---|--------|",
        ]
    )
    for row in drop_stats:
        lines.append(
            f"| {row['dataset']} | {row['architecture']} | {row['seed_count']} | "
            f"{row['friedman_x2']:.2f} | {row['p_value']:.3f} | {row['significance']} |"
        )

    lines.extend(
        [
            "",
            "**表C5 U-Net vs DeepLabV3+ 的配对比较（共享 5 种子，interior IoU）**",
            "",
            "| 数据集 | 条件 | U-Net IoU | DLV3+ IoU | 差异 | Wilcoxon p |",
            "|--------|------|-----------|-----------|------|------------|",
        ]
    )
    for row in compute_architecture_comparison():
        lines.append(
            f"| {row['dataset']} | {row['condition']} | {row['unet_iou']:.4f} | "
            f"{row['dlv3_iou']:.4f} | {row['diff']:+.4f} | {format_p(row['p_value'])} |"
        )

    lines.extend(
        [
            "",
            "注：附录C中 interior IoU 对应代码实现里的 `miou` 字段，反映晶粒内部区域一致性；正文主结果仍以 boundary-positive IoU 为核心指标。",
        ]
    )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(OUT_MD)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def format_mean_std(rows: list[dict[str, str]], preprocess: str) -> str:
    values = [float(row["miou"]) for row in rows if row["preprocess"] == preprocess]
    return f"{mean(values):.4f} ± {(stdev(values) if len(values) > 1 else 0.0):.3f}"


def compute_degradation_sensitivity() -> list[tuple[str, float, float, float]]:
    results: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"all": [], "316L": [], "Ti alloy": []})
    dataset_key_to_label = {"316l": "316L", "tio": "Ti alloy"}
    for _dataset, _arch, task, _arch_key in CONFIGS:
        clean_rows = read_csv(SUMMARY_ROOT / task / "clean_summary.csv")
        degraded_rows = read_csv(SUMMARY_ROOT / task / "degraded_summary.csv")
        clean_map = {(row["architecture"], row["preprocess"], row["seed"]): float(row["miou"]) for row in clean_rows}
        for row in degraded_rows:
            if not row["level"].endswith("_l4"):
                continue
            key = (row["architecture"], row["preprocess"], row["seed"])
            clean_value = clean_map[key]
            drop = (clean_value - float(row["miou"])) / clean_value * 100.0 if clean_value else 0.0
            label = dataset_key_to_label[row["dataset_key"]]
            results[row["degradation"]]["all"].append(drop)
            results[row["degradation"]][label].append(drop)
    order = ["gaussian", "salt_pepper", "brightness_contrast", "blur", "poisson"]
    labels = {
        "gaussian": "高斯噪声",
        "salt_pepper": "椒盐噪声",
        "brightness_contrast": "对比度变化",
        "blur": "高斯模糊",
        "poisson": "泊松噪声",
    }
    return [
        (
            labels[name],
            mean(results[name]["all"]),
            mean(results[name]["316L"]),
            mean(results[name]["Ti alloy"]),
        )
        for name in order
    ]


def compute_stats_tables() -> tuple[list[dict[str, float | str]], list[dict[str, float | str]]]:
    clean_stats: list[dict[str, float | str]] = []
    drop_stats: list[dict[str, float | str]] = []
    for dataset, architecture, task, arch_key in CONFIGS:
        clean_rows = [row for row in read_csv(SUMMARY_ROOT / task / "clean_summary.csv") if row["architecture"] == arch_key]
        by_preprocess: dict[str, dict[int, float]] = defaultdict(dict)
        for row in clean_rows:
            by_preprocess[row["preprocess"]][int(row["seed"])] = float(row["miou"])
        preprocesses = [name for name in PREPROCESS_ORDER if name in by_preprocess]
        common_seeds = sorted(set.intersection(*(set(by_preprocess[name].keys()) for name in preprocesses)))
        groups = [[by_preprocess[name][seed] for seed in common_seeds] for name in preprocesses]
        kw_h, kw_p = stats.kruskal(*groups)
        fr_x2, fr_p = stats.friedmanchisquare(*groups)
        clean_stats.append(
            {
                "dataset": dataset,
                "architecture": architecture,
                "seed_count": len(common_seeds),
                "kw_h": kw_h,
                "kw_p": kw_p,
                "friedman_x2": fr_x2,
                "friedman_p": fr_p,
            }
        )

        degraded_rows = [row for row in read_csv(SUMMARY_ROOT / task / "degraded_summary.csv") if row["architecture"] == arch_key]
        clean_map = {(row["preprocess"], int(row["seed"])): float(row["miou"]) for row in clean_rows}
        degraded_buckets: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        for row in degraded_rows:
            degraded_buckets[row["preprocess"]][int(row["seed"])].append(float(row["miou"]))
        drop_by_preprocess: dict[str, dict[int, float]] = defaultdict(dict)
        for preprocess in PREPROCESS_ORDER:
            for seed, values in degraded_buckets[preprocess].items():
                clean_value = clean_map[(preprocess, seed)]
                drop_by_preprocess[preprocess][seed] = (clean_value - float(np.mean(values))) / clean_value * 100.0 if clean_value else 0.0
        common_drop_seeds = sorted(set.intersection(*(set(drop_by_preprocess[name].keys()) for name in PREPROCESS_ORDER)))
        drop_groups = [[drop_by_preprocess[name][seed] for seed in common_drop_seeds] for name in PREPROCESS_ORDER]
        drop_x2, drop_p = stats.friedmanchisquare(*drop_groups)
        drop_stats.append(
            {
                "dataset": dataset,
                "architecture": architecture,
                "seed_count": len(common_drop_seeds),
                "friedman_x2": drop_x2,
                "p_value": drop_p,
                "significance": "*" if drop_p < 0.05 else "n.s.",
            }
        )
    return clean_stats, drop_stats


def compute_architecture_comparison() -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for dataset, unet_task, dlv3_task in [("316L", "dim1_316l_preprocess", "dim2_316l_architecture"), ("Ti alloy", "dim1_tio_preprocess", "dim2_tio_architecture")]:
        unet_clean = seed_level_means(read_csv(SUMMARY_ROOT / unet_task / "clean_summary.csv"), "miou")
        dlv3_clean = seed_level_means(read_csv(SUMMARY_ROOT / dlv3_task / "clean_summary.csv"), "miou")
        rows.append(
            {
                "dataset": dataset,
                "condition": "干净",
                "unet_iou": mean(unet_clean),
                "dlv3_iou": mean(dlv3_clean),
                "diff": mean(unet_clean) - mean(dlv3_clean),
                "p_value": stats.wilcoxon(unet_clean, dlv3_clean, alternative="two-sided").pvalue,
            }
        )
        unet_degraded = seed_level_means(read_csv(SUMMARY_ROOT / unet_task / "degraded_summary.csv"), "miou")
        dlv3_degraded = seed_level_means(read_csv(SUMMARY_ROOT / dlv3_task / "degraded_summary.csv"), "miou")
        rows.append(
            {
                "dataset": dataset,
                "condition": "平均退化",
                "unet_iou": mean(unet_degraded),
                "dlv3_iou": mean(dlv3_degraded),
                "diff": mean(unet_degraded) - mean(dlv3_degraded),
                "p_value": stats.wilcoxon(unet_degraded, dlv3_degraded, alternative="two-sided").pvalue,
            }
        )
    return rows


def seed_level_means(rows: list[dict[str, str]], key: str) -> list[float]:
    buckets: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        seed = int(row["seed"])
        if seed in SHARED_SEEDS:
            buckets[seed].append(float(row[key]))
    return [mean(buckets[seed]) for seed in SHARED_SEEDS]


def format_p(value: float) -> str:
    if value < 1e-4:
        return "< 0.0001"
    return f"{value:.3f}"


if __name__ == "__main__":
    main()
