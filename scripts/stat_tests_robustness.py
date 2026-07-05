"""Additional statistical tests for robustness analyses."""
from __future__ import annotations

import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

# Results summaries directory. Override by setting SEGTRUE_SUMMARIES (env var).
# Defaults to <repo_root>/results/summaries.
_REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARIES = Path(os.environ.get("SEGTRUE_SUMMARIES", _REPO_ROOT / "results" / "summaries"))


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (idx, p) in enumerate(indexed):
        value = (m - rank) * p
        running_max = max(running_max, value)
        adjusted[idx] = min(running_max, 1.0)
    return adjusted


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_rows() -> tuple[list[dict], list[dict]]:
    clean_rows: list[dict] = []
    degraded_rows: list[dict] = []
    for folder in SUMMARIES.iterdir():
        cp = folder / "clean_summary.csv"
        dp = folder / "degraded_summary.csv"
        if cp.exists():
            clean_rows.extend(read_csv(cp))
        if dp.exists():
            degraded_rows.extend(read_csv(dp))
    return clean_rows, degraded_rows


def print_pairwise_vs_best(
    values_by_prep: dict[str, dict[int, float]],
    common_seeds: list[int],
    lower_is_better: bool,
) -> None:
    preps = sorted(values_by_prep.keys())
    best_prep = (
        min(preps, key=lambda p: np.mean([values_by_prep[p][s] for s in common_seeds]))
        if lower_is_better
        else max(preps, key=lambda p: np.mean([values_by_prep[p][s] for s in common_seeds]))
    )
    best_vals = [values_by_prep[best_prep][s] for s in common_seeds]
    print(f"\nBest preprocess: {best_prep}")

    if len(common_seeds) >= 5:
        pairwise_results: list[tuple[str, float]] = []
        for prep in preps:
            if prep == best_prep:
                continue
            other_vals = [values_by_prep[prep][s] for s in common_seeds]
            if lower_is_better:
                _stat, p_val = stats.wilcoxon(other_vals, best_vals, alternative="greater")
            else:
                _stat, p_val = stats.wilcoxon(best_vals, other_vals, alternative="greater")
            pairwise_results.append((prep, float(p_val)))

        adjusted = holm_adjust([p for _name, p in pairwise_results])
        for (prep, raw_p), adj_p in zip(pairwise_results, adjusted):
            print(
                f"  vs {prep:<15} Wilcoxon raw p={raw_p:.4f}, "
                f"Holm p={adj_p:.4f} (one-sided)"
            )
    else:
        for prep in preps:
            if prep == best_prep:
                continue
            other_vals = [values_by_prep[prep][s] for s in common_seeds]
            t_stat, p_val = stats.ttest_rel(best_vals, other_vals)
            print(f"  vs {prep:<15} paired t p={p_val:.4f}, t={t_stat:.3f}")


def main():
    clean_rows, degraded_rows = load_rows()

    print("=" * 80)
    print("TEST 4: Does preprocessing affect robustness (Drop%)?")
    print("=" * 80)

    for dataset in ["316l", "tio"]:
        for arch in ["unet_r34", "deeplabv3plus_r34"]:
            clean_miou: dict[tuple[str, int], float] = {}
            for row in clean_rows:
                if row["dataset_key"] == dataset and row["architecture"] == arch:
                    clean_miou[(row["preprocess"], int(row["seed"]))] = float(row["miou"])

            deg_agg: dict[tuple[str, int], list[float]] = defaultdict(list)
            for row in degraded_rows:
                if row["dataset_key"] == dataset and row["architecture"] == arch:
                    deg_agg[(row["preprocess"], int(row["seed"]))].append(float(row["miou"]))

            deg_miou: dict[tuple[str, int], float] = {k: float(np.mean(v)) for k, v in deg_agg.items()}

            drop_pct: dict[str, dict[int, float]] = defaultdict(dict)
            for (prep, seed), clean_val in clean_miou.items():
                deg_val = deg_miou.get((prep, seed))
                if deg_val is not None and clean_val > 0:
                    drop_pct[prep][seed] = (clean_val - deg_val) / clean_val * 100.0

            preps = sorted(drop_pct.keys())
            if not preps:
                continue

            common_seeds = sorted(set.intersection(*(set(drop_pct[p].keys()) for p in preps)))
            if len(common_seeds) < 3:
                continue

            print(f"\n--- {dataset.upper()} / {arch} (n_seeds={len(common_seeds)}) ---")
            print(f"{'Preprocess':<15} {'mean Drop%':>12} {'std':>10}")
            for prep in preps:
                vals = [drop_pct[prep][seed] for seed in common_seeds]
                print(f"{prep:<15} {np.mean(vals):>12.4f} {np.std(vals, ddof=1):>10.4f}")

            matrix = np.array([[drop_pct[prep][seed] for prep in preps] for seed in common_seeds])
            stat_fr, p_fr = stats.friedmanchisquare(*[matrix[:, i] for i in range(len(preps))])
            print(f"\nFriedman (Drop% across preprocesses): chi2={stat_fr:.4f}, p={p_fr:.4f}")
            print(
                "SIGNIFICANT: preprocessing affects robustness"
                if p_fr < 0.05
                else "NOT significant: no detectable preprocessing effect on robustness"
            )

            print_pairwise_vs_best(drop_pct, common_seeds, lower_is_better=True)

    print("\n" + "=" * 80)
    print("TEST 5: TIO U-Net preprocessing effect per degradation type")
    print("=" * 80)

    tio_unet_deg = [
        row
        for row in degraded_rows
        if row["dataset_key"] == "tio" and row["architecture"] == "unet_r34"
    ]
    tio_unet_clean = {
        (row["preprocess"], int(row["seed"])): float(row["miou"])
        for row in clean_rows
        if row["dataset_key"] == "tio" and row["architecture"] == "unet_r34"
    }

    for deg_type in sorted({row["degradation"] for row in tio_unet_deg}):
        deg_subset = [row for row in tio_unet_deg if row["degradation"] == deg_type]

        agg: dict[tuple[str, int], list[float]] = defaultdict(list)
        for row in deg_subset:
            agg[(row["preprocess"], int(row["seed"]))].append(float(row["miou"]))

        drop_by_prep: dict[str, dict[int, float]] = defaultdict(dict)
        for (prep, seed), vals in agg.items():
            clean_val = tio_unet_clean.get((prep, seed))
            if clean_val and clean_val > 0:
                drop_by_prep[prep][seed] = (clean_val - float(np.mean(vals))) / clean_val * 100.0

        preps = sorted(drop_by_prep.keys())
        if not preps:
            continue

        common_seeds = sorted(set.intersection(*(set(drop_by_prep[p].keys()) for p in preps)))
        if len(common_seeds) < 3:
            continue

        print(f"\n--- Degradation: {deg_type} (n_seeds={len(common_seeds)}) ---")
        for prep in preps:
            vals = [drop_by_prep[prep][seed] for seed in common_seeds]
            print(f"  {prep:<15} Drop% = {np.mean(vals):>8.3f} ± {np.std(vals, ddof=1):.3f}")

        matrix = np.array([[drop_by_prep[prep][seed] for prep in preps] for seed in common_seeds])
        stat_fr, p_fr = stats.friedmanchisquare(*[matrix[:, i] for i in range(len(preps))])
        print(f"  Friedman: chi2={stat_fr:.4f}, p={p_fr:.4f}")
        print(
            "  SIGNIFICANT"
            if p_fr < 0.05
            else "  NOT significant"
        )

        print_pairwise_vs_best(drop_by_prep, common_seeds, lower_is_better=True)


if __name__ == "__main__":
    main()
