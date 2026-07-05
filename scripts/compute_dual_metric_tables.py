"""Compute dual-metric (GI-IoU + GB-IoU) result tables, written to a markdown file.

Generates the paper's quantitative tables as dual-metric (region + boundary)
variants from the aggregated summaries under results/summaries/, including:
- clean-condition per-strategy mean±std and best-vs-RGB gap (paper Table 1, Appendix Table 10)
- per-degradation average Drop% at L4 (paper Table 2)
- per-preprocess × degradation Drop% for U-Net on each dataset (paper Tables 4 & 5, Appendix Tables 11 & 12)
- U-Net vs DeepLabV3+ paired comparison (paper Table 6)
- Friedman / Kruskal-Wallis significance on clean and on degraded Drop% (appendix)

Note: table numbers refer to the submitted manuscript; if the numbering shifts
during copy-editing, map by the descriptions above rather than by the numbers.
"""
import sys, io, csv, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from pathlib import Path
from scipy.stats import friedmanchisquare, kruskal, wilcoxon

PP = ['rgb', 'sobel', 'canny', 'gabor', 'sobel_gabor', 'clahe', 'lbp']
PP_LABEL = {
    'rgb': 'RGB', 'sobel': 'RGB+Sobel', 'canny': 'RGB+Canny', 'gabor': 'RGB+Gabor',
    'sobel_gabor': 'RGB+Sobel+Gabor', 'clahe': 'RGB+CLAHE', 'lbp': 'RGB+LBP',
}
DEG = ['gaussian', 'salt_pepper', 'poisson', 'blur', 'brightness_contrast']
DEG_CN = {
    'gaussian': '高斯', 'salt_pepper': '椒盐', 'poisson': '泊松',
    'blur': '模糊', 'brightness_contrast': '对比',
}
LEVEL_PREFIX = {'gaussian': 'gaussian', 'salt_pepper': 'sp', 'poisson': 'poisson',
                'blur': 'blur', 'brightness_contrast': 'bc'}

COMBOS = [
    ('U-Net', '316L', '316l', 'unet_r34', 'dim1_316l_preprocess'),
    ('U-Net', 'Ti alloy', 'tio', 'unet_r34', 'dim1_tio_preprocess'),
    ('DLV3+', '316L', '316l', 'deeplabv3plus_r34', 'dim2_316l_architecture'),
    ('DLV3+', 'Ti alloy', 'tio', 'deeplabv3plus_r34', 'dim2_tio_architecture'),
]


def load_csv(p):
    return list(csv.DictReader(Path(p).open(encoding='utf-8')))


def main():
    buf = []

    def w(line=''):
        print(line)
        buf.append(line)

    # ========= Part 1: Clean mean±std per preprocess, dual metric =========
    w('## Clean per-strategy mean ± std (dual metric; paper Appendix Table 10)')
    w()
    w('| Preprocess | U-Net 316L mIoU | U-Net 316L BIoU | U-Net Ti alloy mIoU | U-Net Ti alloy BIoU | DLV3+ 316L mIoU | DLV3+ 316L BIoU | DLV3+ Ti alloy mIoU | DLV3+ Ti alloy BIoU |')
    w('|---|---|---|---|---|---|---|---|---|')
    for pp in PP:
        row = [PP_LABEL[pp]]
        for arch, ds_lbl, ds, arch_id, task in COMBOS:
            rows = {r['preprocess']: r for r in load_csv(f'results/summaries/{task}/clean_summary_mean_std.csv')}
            r = rows[pp]
            m_mean, m_std = float(r['miou_mean']), float(r['miou_std'])
            b_mean, b_std = float(r['boundary_miou_mean']), float(r['boundary_miou_std'])
            row.append(f'{m_mean:.4f}±{m_std:.4f}')
            row.append(f'{b_mean:.4f}±{b_std:.4f}')
        w('| ' + ' | '.join(row) + ' |')
    w()

    # ========= Part 2: Clean Friedman + KW per combo, both metrics =========
    w('## Clean Friedman + Kruskal-Wallis (both metrics)')
    w()
    w('| Dataset | Arch | n_seeds | mIoU KW H | mIoU KW p | mIoU Fried χ² | mIoU Fried p | BIoU KW H | BIoU KW p | BIoU Fried χ² | BIoU Fried p |')
    w('|---|---|---|---|---|---|---|---|---|---|---|')
    for arch, ds_lbl, ds, arch_id, task in COMBOS:
        base = Path(f'results/runs/{task}/{ds}/{arch_id}')
        seeds = sorted({int(sd.name.split('_', 1)[1])
                        for pp in PP if (base / pp).exists()
                        for sd in (base / pp).iterdir() if sd.name.startswith('seed_')})
        mrows, brows = [], []
        for sd in seeds:
            m_vec, b_vec, ok = [], [], True
            for pp in PP:
                f = base / pp / f'seed_{sd}' / 'test_clean_metrics.json'
                if not f.exists():
                    ok = False
                    break
                m = json.loads(f.read_text())
                m_vec.append(m['miou'])
                b_vec.append(m['boundary_miou'])
            if ok:
                mrows.append(m_vec)
                brows.append(b_vec)

        def stats(rows):
            cols = list(zip(*rows))
            f_chi2, f_p = friedmanchisquare(*cols)
            k_h, k_p = kruskal(*cols)
            return k_h, k_p, f_chi2, f_p

        mk_h, mk_p, mf_chi2, mf_p = stats(mrows)
        bk_h, bk_p, bf_chi2, bf_p = stats(brows)
        w(f'| {ds_lbl} | {arch} | {len(mrows)} | {mk_h:.2f} | {mk_p:.3f} | {mf_chi2:.2f} | {mf_p:.3f} | {bk_h:.2f} | {bk_p:.3f} | {bf_chi2:.2f} | {bf_p:.3f} |')
    w()

    # ========= Part 3: U-Net L4 Drop% per preprocess × degradation, dual metric =========
    w('## U-Net L4 Drop% per preprocessor × degradation, dual metric (paper Tables 4 & 5, Appendix Tables 11 & 12)')
    for arch_id, ds_lbl, ds, task, tag in [
        ('unet_r34', '316L', '316l', 'dim1_316l_preprocess', 'Table 4 / Appendix Table 11'),
        ('unet_r34', 'Ti alloy', 'tio', 'dim1_tio_preprocess', 'Table 5 / Appendix Table 12'),
    ]:
        clean_rows = {r['preprocess']: r for r in load_csv(f'results/summaries/{task}/clean_summary_mean_std.csv')}
        deg_rows = load_csv(f'results/summaries/{task}/degraded_summary_mean_std.csv')
        idx = {(r['preprocess'], r['degradation'], r['level']): r for r in deg_rows}
        w()
        w(f'### {tag} (U-Net {ds_lbl})')
        w()
        header = '| Preprocess | ' + ' | '.join(f'{DEG_CN[d]} mIoU | {DEG_CN[d]} BIoU' for d in DEG) + ' | 均值 mIoU | 均值 BIoU |'
        sep = '|---|' + '|'.join(['---'] * (len(DEG) * 2 + 2)) + '|'
        w(header)
        w(sep)
        for pp in PP:
            clean_m = float(clean_rows[pp]['miou_mean'])
            clean_b = float(clean_rows[pp]['boundary_miou_mean'])
            m_drops, b_drops = [], []
            cells = [PP_LABEL[pp]]
            for d in DEG:
                level = f'{LEVEL_PREFIX[d]}_l4'
                r = idx[(pp, d, level)]
                m = float(r['miou_mean'])
                b = float(r['boundary_miou_mean'])
                dm = (clean_m - m) / clean_m * 100
                db = (clean_b - b) / clean_b * 100
                m_drops.append(dm)
                b_drops.append(db)
                cells.append(f'{dm:.2f}%')
                cells.append(f'{db:.2f}%')
            cells.append(f'{sum(m_drops) / len(m_drops):.2f}%')
            cells.append(f'{sum(b_drops) / len(b_drops):.2f}%')
            w('| ' + ' | '.join(cells) + ' |')
    w()

    # ========= Part 4: per-degradation avg Drop% at L4, dual metric =========
    w('## Per-degradation average Drop% at L4, all retained experiments (dual metric; paper Table 2)')
    w()
    agg = {}
    for arch, ds_lbl, ds, arch_id, task in COMBOS:
        clean_rows = {r['preprocess']: r for r in load_csv(f'results/summaries/{task}/clean_summary_mean_std.csv')}
        deg_rows = load_csv(f'results/summaries/{task}/degraded_summary_mean_std.csv')
        for r in deg_rows:
            if not r['level'].endswith('l4'):
                continue
            d = r['degradation']
            pp = r['preprocess']
            cm = float(clean_rows[pp]['miou_mean'])
            cb = float(clean_rows[pp]['boundary_miou_mean'])
            m = float(r['miou_mean'])
            b = float(r['boundary_miou_mean'])
            dm = (cm - m) / cm * 100
            db = (cb - b) / cb * 100
            agg.setdefault((ds_lbl, d), {'miou': [], 'biou': []})
            agg[(ds_lbl, d)]['miou'].append(dm)
            agg[(ds_lbl, d)]['biou'].append(db)

    w('| 退化类型 | 全部 mIoU Drop% | 全部 BIoU Drop% | 316L mIoU Drop% | 316L BIoU Drop% | Ti alloy mIoU Drop% | Ti alloy BIoU Drop% |')
    w('|---|---|---|---|---|---|---|')
    for d in DEG:
        row_m = agg[('316L', d)]['miou'] + agg[('Ti alloy', d)]['miou']
        row_b = agg[('316L', d)]['biou'] + agg[('Ti alloy', d)]['biou']
        m_overall = sum(row_m) / len(row_m)
        b_overall = sum(row_b) / len(row_b)
        m_316 = sum(agg[('316L', d)]['miou']) / len(agg[('316L', d)]['miou'])
        b_316 = sum(agg[('316L', d)]['biou']) / len(agg[('316L', d)]['biou'])
        m_tio = sum(agg[('Ti alloy', d)]['miou']) / len(agg[('Ti alloy', d)]['miou'])
        b_tio = sum(agg[('Ti alloy', d)]['biou']) / len(agg[('Ti alloy', d)]['biou'])
        w(f'| {DEG_CN[d]} | {m_overall:.2f}% | {b_overall:.2f}% | {m_316:.2f}% | {b_316:.2f}% | {m_tio:.2f}% | {b_tio:.2f}% |')
    w()

    # ========= Part 5: Degraded Drop% Friedman (B2) dual metric =========
    w('## Degraded avg Drop% Friedman (both metrics)')
    w()
    w('| Dataset | Arch | n_seeds | mIoU Fried χ² | mIoU Fried p | sig | BIoU Fried χ² | BIoU Fried p | sig |')
    w('|---|---|---|---|---|---|---|---|---|')
    for arch, ds_lbl, ds, arch_id, task in COMBOS:
        base = Path(f'results/runs/{task}/{ds}/{arch_id}')
        seeds = sorted({int(sd.name.split('_', 1)[1])
                        for pp in PP if (base / pp).exists()
                        for sd in (base / pp).iterdir() if sd.name.startswith('seed_')})
        mrows, brows = [], []
        for sd in seeds:
            m_vec, b_vec, ok = [], [], True
            for pp in PP:
                d = base / pp / f'seed_{sd}'
                cf = d / 'test_clean_metrics.json'
                df_ = d / 'test_degraded_metrics.csv'
                if not (cf.exists() and df_.exists()):
                    ok = False
                    break
                c = json.loads(cf.read_text())
                cm = c['miou']
                cb = c['boundary_miou']
                m_drops, b_drops = [], []
                for r in csv.DictReader(df_.open(encoding='utf-8')):
                    m_drops.append((cm - float(r['miou'])) / cm)
                    b_drops.append((cb - float(r['boundary_miou'])) / cb)
                m_vec.append(sum(m_drops) / len(m_drops))
                b_vec.append(sum(b_drops) / len(b_drops))
            if ok:
                mrows.append(m_vec)
                brows.append(b_vec)

        def fried(rows):
            cols = list(zip(*rows))
            c, p = friedmanchisquare(*cols)
            return c, p

        mc, mp = fried(mrows)
        bc, bp = fried(brows)
        msig = '显著' if mp < 0.05 else 'n.s.'
        bsig = '显著' if bp < 0.05 else 'n.s.'
        w(f'| {ds_lbl} | {arch} | {len(mrows)} | {mc:.2f} | {mp:.3f} | {msig} | {bc:.2f} | {bp:.3f} | {bsig} |')
    w()

    # ========= Part 6: Architecture paired comparison (T7) dual metric =========
    w('## U-Net vs DLV3+ paired comparison (both metrics; paper Table 6)')
    w()
    w('| Dataset | Condition | U-Net mIoU | DLV3+ mIoU | Δ mIoU | Wilcoxon p (mIoU) | U-Net BIoU | DLV3+ BIoU | Δ BIoU | Wilcoxon p (BIoU) |')
    w('|---|---|---|---|---|---|---|---|---|---|')
    shared_seeds = [42, 2024, 12345, 7, 123]
    for ds_lbl, ds in [('316L', '316l'), ('Ti alloy', 'tio')]:
        u_task = 'dim1_316l_preprocess' if ds == '316l' else 'dim1_tio_preprocess'
        d_task = 'dim2_316l_architecture' if ds == '316l' else 'dim2_tio_architecture'

        def per_seed_avg(task, arch_id, condition):
            base = Path(f'results/runs/{task}/{ds}/{arch_id}')
            out = {'miou': {}, 'biou': {}}
            for sd in shared_seeds:
                mvals, bvals = [], []
                for pp in PP:
                    d = base / pp / f'seed_{sd}'
                    if condition == 'clean':
                        cf = d / 'test_clean_metrics.json'
                        if not cf.exists():
                            return None
                        c = json.loads(cf.read_text())
                        mvals.append(c['miou'])
                        bvals.append(c['boundary_miou'])
                    else:
                        df_ = d / 'test_degraded_metrics.csv'
                        if not df_.exists():
                            return None
                        mvv, bvv = [], []
                        for r in csv.DictReader(df_.open(encoding='utf-8')):
                            mvv.append(float(r['miou']))
                            bvv.append(float(r['boundary_miou']))
                        mvals.append(sum(mvv) / len(mvv))
                        bvals.append(sum(bvv) / len(bvv))
                out['miou'][sd] = sum(mvals) / len(mvals)
                out['biou'][sd] = sum(bvals) / len(bvals)
            return out

        for cond_name, cond in [('干净', 'clean'), ('平均退化', 'deg')]:
            u = per_seed_avg(u_task, 'unet_r34', cond)
            d = per_seed_avg(d_task, 'deeplabv3plus_r34', cond)
            u_m = [u['miou'][s] for s in shared_seeds]
            d_m = [d['miou'][s] for s in shared_seeds]
            u_b = [u['biou'][s] for s in shared_seeds]
            d_b = [d['biou'][s] for s in shared_seeds]
            _, m_p = wilcoxon([a - b for a, b in zip(u_m, d_m)])
            _, b_p = wilcoxon([a - b for a, b in zip(u_b, d_b)])
            w(f'| {ds_lbl} | {cond_name} | {sum(u_m)/5:.4f} | {sum(d_m)/5:.4f} | {(sum(u_m)-sum(d_m))/5:+.4f} | {m_p:.3f} | {sum(u_b)/5:.4f} | {sum(d_b)/5:.4f} | {(sum(u_b)-sum(d_b))/5:+.4f} | {b_p:.3f} |')
    w()

    out = Path('results/summaries/path_a_dual_metric_tables.md')
    out.write_text('\n'.join(buf), encoding='utf-8')
    print(f'\n[saved to {out}]')


if __name__ == '__main__':
    main()
