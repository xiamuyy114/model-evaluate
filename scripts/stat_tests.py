"""Statistical tests for the paper revision."""
from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict
from pathlib import Path
from itertools import combinations

import numpy as np

try:
    from scipy import stats
except ImportError:
    print("ERROR: scipy is required. Run: pip install scipy")
    sys.exit(1)

# Results summaries directory. Override by setting SEGTRUE_SUMMARIES (env var)
# or passing --summaries on the command line below. Defaults to
# <repo_root>/results/summaries.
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


def load_clean_data() -> dict[str, list[dict]]:
    """Load all clean summary CSVs, keyed by (dataset, architecture)."""
    sources = {
        "dim1_316l_preprocess": ("316l", "unet_r34"),
        "dim1_tio_preprocess": ("tio", "unet_r34"),
        "dim2_316l_architecture": ("316l", "deeplabv3plus_r34"),
        "dim2_tio_architecture": ("tio", "deeplabv3plus_r34"),
    }
    all_rows = []
    for folder, (ds, arch) in sources.items():
        path = SUMMARIES / folder / "clean_summary.csv"
        if path.exists():
            rows = read_csv(path)
            all_rows.extend(rows)
    return all_rows


def load_degraded_data() -> list[dict]:
    all_rows = []
    for folder in SUMMARIES.iterdir():
        path = folder / "degraded_summary.csv"
        if path.exists():
            all_rows.extend(read_csv(path))
    return all_rows


def test_clean_miou_significance(clean_rows: list[dict]):
    """Paired t-test / Wilcoxon for clean mIoU across preprocessing methods."""
    print("=" * 80)
    print("TEST 1: Clean mIoU — paired comparisons across preprocessing (same seed)")
    print("=" * 80)

    for dataset in ["316l", "tio"]:
        for arch in ["unet_r34", "deeplabv3plus_r34"]:
            subset = [r for r in clean_rows
                      if r["dataset_key"] == dataset and r["architecture"] == arch]
            if not subset:
                continue

            # Group by preprocess, keyed by seed
            by_prep: dict[str, dict[int, float]] = defaultdict(dict)
            for r in subset:
                by_prep[r["preprocess"]][int(r["seed"])] = float(r["miou"])

            preps = sorted(by_prep.keys())
            # Find common seeds
            common_seeds = sorted(set.intersection(*(set(by_prep[p].keys()) for p in preps)))

            print(f"\n--- {dataset.upper()} / {arch} (n_seeds={len(common_seeds)}) ---")
            print(f"{'Preprocess':<15} {'mean mIoU':>10} {'std':>10}")
            for p in preps:
                vals = [by_prep[p][s] for s in common_seeds]
                print(f"{p:<15} {np.mean(vals):>10.5f} {np.std(vals, ddof=1):>10.5f}")

            # Kruskal-Wallis (non-parametric one-way)
            groups = [[by_prep[p][s] for s in common_seeds] for p in preps]
            if len(common_seeds) >= 3:
                stat_kw, p_kw = stats.kruskal(*groups)
                print(f"\nKruskal-Wallis: H={stat_kw:.4f}, p={p_kw:.4f}")
            else:
                print(f"\nKruskal-Wallis: skipped (n={len(common_seeds)} < 3)")

            # Friedman test (repeated measures non-parametric)
            if len(common_seeds) >= 3 and len(preps) >= 2:
                matrix = np.array([[by_prep[p][s] for p in preps] for s in common_seeds])
                stat_fr, p_fr = stats.friedmanchisquare(*[matrix[:, i] for i in range(len(preps))])
                print(f"Friedman: chi2={stat_fr:.4f}, p={p_fr:.4f}")

            # Pairwise best vs others
            best_prep = max(preps, key=lambda p: np.mean([by_prep[p][s] for s in common_seeds]))
            best_vals = [by_prep[best_prep][s] for s in common_seeds]
            print(f"\nBest preprocess: {best_prep}")
            pairwise_results = []
            for p in preps:
                if p == best_prep:
                    continue
                other_vals = [by_prep[p][s] for s in common_seeds]
                if len(common_seeds) >= 5:
                    stat_w, p_w = stats.wilcoxon(best_vals, other_vals, alternative="greater")
                    pairwise_results.append((p, float(p_w)))
                else:
                    t_stat, p_t = stats.ttest_rel(best_vals, other_vals)
                    print(f"  vs {p:<15} paired t p={p_t:.4f} (two-sided), t={t_stat:.3f}")
            if pairwise_results:
                adj = holm_adjust([p for _name, p in pairwise_results])
                for (name, raw_p), adj_p in zip(pairwise_results, adj):
                    print(
                        f"  vs {name:<15} Wilcoxon raw p={raw_p:.4f}, "
                        f"Holm p={adj_p:.4f} (one-sided)"
                    )


def test_architecture_interaction(clean_rows: list[dict], degraded_rows: list[dict]):
    """Two-way analysis: architecture × preprocessing interaction on mIoU."""
    print("\n" + "=" * 80)
    print("TEST 2: Architecture × Preprocessing interaction (two-way ANOVA proxy)")
    print("=" * 80)

    # For dim2, both architectures share seeds 42, 2024, 12345, 7, 123
    shared_seeds = {42, 2024, 12345, 7, 123}

    for dataset in ["316l", "tio"]:
        print(f"\n--- {dataset.upper()} Clean mIoU ---")

        # Collect data: architecture × preprocess × seed → mIoU
        data: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
        for r in clean_rows:
            if r["dataset_key"] != dataset:
                continue
            seed = int(r["seed"])
            if seed not in shared_seeds:
                continue
            key = (r["architecture"], r["preprocess"])
            data[key][seed] = float(r["miou"])

        archs = sorted({k[0] for k in data.keys()})
        preps = sorted({k[1] for k in data.keys()})

        if len(archs) < 2:
            print("  Only one architecture found, skipping interaction test.")
            continue

        # Build matrix for two-way ANOVA-like analysis
        # Use aligned rank transform or simple permutation approach
        seeds = sorted(shared_seeds)

        print(f"  Architectures: {archs}")
        print(f"  Preprocesses: {preps}")
        print(f"  Seeds: {seeds}")

        # Main effect of architecture (paired across seeds and preprocesses)
        arch_a_vals = []
        arch_b_vals = []
        for p in preps:
            for s in seeds:
                va = data.get((archs[0], p), {}).get(s)
                vb = data.get((archs[1], p), {}).get(s)
                if va is not None and vb is not None:
                    arch_a_vals.append(va)
                    arch_b_vals.append(vb)

        if arch_a_vals:
            t_arch, p_arch = stats.ttest_rel(arch_a_vals, arch_b_vals)
            diff = np.mean(arch_a_vals) - np.mean(arch_b_vals)
            print(f"\n  Main effect (architecture): {archs[0]} - {archs[1]} = {diff:+.5f}")
            print(f"    paired t: t={t_arch:.3f}, p={p_arch:.4f}")

        # Interaction: does the architecture gap depend on preprocessing?
        print(f"\n  Architecture gap by preprocessing:")
        arch_gaps: dict[str, list[float]] = {}
        for p in preps:
            gaps = []
            for s in seeds:
                va = data.get((archs[0], p), {}).get(s)
                vb = data.get((archs[1], p), {}).get(s)
                if va is not None and vb is not None:
                    gaps.append(va - vb)
            if gaps:
                arch_gaps[p] = gaps
                print(f"    {p:<15} gap = {np.mean(gaps):+.5f} ± {np.std(gaps, ddof=1):.5f}")

        # Test whether the gap varies by preprocessing (Friedman on the gaps)
        if len(arch_gaps) >= 2 and all(len(v) == len(seeds) for v in arch_gaps.values()):
            gap_matrix = np.array([arch_gaps[p] for p in preps]).T  # seeds × preps
            if gap_matrix.shape[0] >= 3:
                stat_fr, p_fr = stats.friedmanchisquare(*[gap_matrix[:, i] for i in range(gap_matrix.shape[1])])
                print(f"\n  Interaction test (Friedman on arch gaps): chi2={stat_fr:.4f}, p={p_fr:.4f}")
                if p_fr < 0.05:
                    print("  → SIGNIFICANT interaction: architecture advantage depends on preprocessing")
                else:
                    print("  → NOT significant: architecture gap is roughly constant across preprocessing")


def test_degradation_interaction(degraded_rows: list[dict]):
    """Architecture × preprocessing interaction under degradation."""
    print("\n" + "=" * 80)
    print("TEST 3: Architecture × Preprocessing interaction under DEGRADATION")
    print("=" * 80)

    shared_seeds = {42, 2024, 12345, 7, 123}

    for dataset in ["316l", "tio"]:
        # Compute mean degraded mIoU per (arch, prep, seed) across all degradation conditions
        agg: dict[tuple[str, str, int], list[float]] = defaultdict(list)
        for r in degraded_rows:
            if r["dataset_key"] != dataset:
                continue
            seed = int(r["seed"])
            if seed not in shared_seeds:
                continue
            key = (r["architecture"], r["preprocess"], seed)
            agg[key].append(float(r["miou"]))

        # Average across degradation conditions per (arch, prep, seed)
        data: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
        for (arch, prep, seed), vals in agg.items():
            data[(arch, prep)][seed] = np.mean(vals)

        archs = sorted({k[0] for k in data.keys()})
        preps = sorted({k[1] for k in data.keys()})
        seeds = sorted(shared_seeds)

        if len(archs) < 2:
            continue

        print(f"\n--- {dataset.upper()} Mean Degraded mIoU ---")

        # Architecture gap by preprocessing
        arch_gaps: dict[str, list[float]] = {}
        for p in preps:
            gaps = []
            for s in seeds:
                va = data.get((archs[0], p), {}).get(s)
                vb = data.get((archs[1], p), {}).get(s)
                if va is not None and vb is not None:
                    gaps.append(va - vb)
            if gaps:
                arch_gaps[p] = gaps
                print(f"  {p:<15} gap = {np.mean(gaps):+.5f} ± {np.std(gaps, ddof=1):.5f}")

        if len(arch_gaps) >= 2 and all(len(v) == len(seeds) for v in arch_gaps.values()):
            gap_matrix = np.array([arch_gaps[p] for p in preps]).T
            if gap_matrix.shape[0] >= 3:
                stat_fr, p_fr = stats.friedmanchisquare(*[gap_matrix[:, i] for i in range(gap_matrix.shape[1])])
                print(f"\n  Interaction test (Friedman): chi2={stat_fr:.4f}, p={p_fr:.4f}")
                if p_fr < 0.05:
                    print("  → SIGNIFICANT interaction")
                else:
                    print("  → NOT significant")

        # Also: main effect of architecture under degradation
        arch_a_vals = []
        arch_b_vals = []
        for p in preps:
            for s in seeds:
                va = data.get((archs[0], p), {}).get(s)
                vb = data.get((archs[1], p), {}).get(s)
                if va is not None and vb is not None:
                    arch_a_vals.append(va)
                    arch_b_vals.append(vb)
        if arch_a_vals:
            t_stat, p_val = stats.ttest_rel(arch_a_vals, arch_b_vals)
            diff = np.mean(arch_a_vals) - np.mean(arch_b_vals)
            print(f"\n  Main effect: {archs[0]} - {archs[1]} = {diff:+.5f}, t={t_stat:.3f}, p={p_val:.4f}")


def main():
    clean_rows = load_clean_data()
    degraded_rows = load_degraded_data()
    print(f"Loaded {len(clean_rows)} clean rows, {len(degraded_rows)} degraded rows\n")

    test_clean_miou_significance(clean_rows)
    test_architecture_interaction(clean_rows, degraded_rows)
    test_degradation_interaction(degraded_rows)


if __name__ == "__main__":
    main()
