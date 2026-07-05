"""Post-hoc pairwise Wilcoxon on Ti alloy + U-Net degraded Drop% (both metrics)."""
import sys, io, csv, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from pathlib import Path
from itertools import combinations
from scipy.stats import wilcoxon

PP = ['rgb', 'sobel', 'canny', 'gabor', 'sobel_gabor', 'clahe', 'lbp']


def collect_drops(task, ds, arch):
    base = Path(f'results/runs/{task}/{ds}/{arch}')
    seeds = sorted({int(sd.name.split('_', 1)[1])
                    for pp in PP if (base / pp).exists()
                    for sd in (base / pp).iterdir() if sd.name.startswith('seed_')})
    rows_m, rows_b = [], []
    for sd in seeds:
        m_vec, b_vec, ok = [], [], True
        for pp in PP:
            d = base / pp / f'seed_{sd}'
            cf = d / 'test_clean_metrics.json'
            df = d / 'test_degraded_metrics.csv'
            if not (cf.exists() and df.exists()):
                ok = False
                break
            c = json.loads(cf.read_text())
            cm = c['miou']
            cb = c['boundary_miou']
            m_drops, b_drops = [], []
            for r in csv.DictReader(df.open(encoding='utf-8')):
                m_drops.append((cm - float(r['miou'])) / cm)
                b_drops.append((cb - float(r['boundary_miou'])) / cb)
            m_vec.append(sum(m_drops) / len(m_drops))
            b_vec.append(sum(b_drops) / len(b_drops))
        if ok:
            rows_m.append(m_vec)
            rows_b.append(b_vec)
    return seeds, rows_m, rows_b


def holm(pvals):
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running = 0.0
    for k, (orig_idx, p) in enumerate(indexed):
        running = max(running, min(1.0, p * (m - k)))
        adj[orig_idx] = running
    return adj


def pairwise(rows, label):
    cols = list(zip(*rows))
    pairs = list(combinations(range(7), 2))
    raw_p, effects = [], []
    for i, j in pairs:
        diff = [cols[i][k] - cols[j][k] for k in range(len(rows))]
        if all(d == 0 for d in diff):
            raw_p.append(1.0)
        else:
            _, p = wilcoxon(diff)
            raw_p.append(p)
        effects.append(sum(diff) / len(diff))
    adj = holm(raw_p)
    print()
    print(f'=== {label}  (n={len(rows)} seeds, 21 pairs, Holm-Bonferroni) ===')
    header = f"{'pair':<32} {'mean diff Drop%':>18} {'raw p':>10} {'Holm p':>10}  sig"
    print(header)
    print('-' * len(header))
    combined = sorted(zip(pairs, effects, raw_p, adj), key=lambda x: x[3])
    for (i, j), mean_diff, rp, ap in combined:
        tag = '***' if ap < 0.001 else ('**' if ap < 0.01 else ('*' if ap < 0.05 else ''))
        pair_str = f'{PP[i]} vs {PP[j]}'
        print(f'{pair_str:<32} {mean_diff * 100:>+17.3f}% {rp:>10.4f} {ap:>10.4f}  {tag}')


if __name__ == "__main__":
    seeds, rows_m, rows_b = collect_drops('dim1_tio_preprocess', 'tio', 'unet_r34')
    print(f'Ti alloy + U-Net, seeds = {seeds}')
    pairwise(rows_m, 'Ti alloy + U-Net  avg degraded Drop% (mIoU)')
    pairwise(rows_b, 'Ti alloy + U-Net  avg degraded Drop% (BIoU)')
