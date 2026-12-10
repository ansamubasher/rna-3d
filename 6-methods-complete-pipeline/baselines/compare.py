"""Put every method between the three reference points: Random (floor), MMseqs2 (paper baseline), Oracle (ceiling).

Usage:  python -m baselines.compare
Reads:  results/method1/candidates_local.csv   (Sequence alignment, Random - re-run here)
        results/baselines/oracle_best.csv       (Oracle)
        results/baselines/mmseqs2_candidates.csv (MMseqs2, if it was run)
Writes: results/baselines/comparison.csv, comparison.md, statistics.txt, chart_reference_ladder.svg
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from method1.stats import compare  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..')
OUT = os.path.join(ROOT, 'results', 'baselines')

# Rows taken from the Colab runs (per-query scores were not available here): (mean, median, share >= 0.45)
NOTEBOOK_ROWS = {'Method 1: Rfam only': (0.187, 0.000, 0.241), 'Method 1: Rfam + fallback': (0.298, 0.163, 0.265),
                 'Method 3: embedding (plain)': (0.133, 0.106, 0.042),
                 'Method 3: embedding, standardised': (0.212, 0.121, 0.139)}

ROLE = {'Random': 'lower reference', 'MMseqs2': 'paper baseline', 'Oracle': 'upper reference',
        'Sequence alignment': 'team baseline (shared)', 'Method 1: Rfam only': 'method (Colab numbers)',
        'Method 1: Rfam + fallback': 'method (Colab numbers)',
        'Method 3: embedding (plain)': 'method (Colab numbers)',
        'Method 3: embedding, standardised': 'method (Colab numbers)',
        '4-mer composition': 'extra check (re-run here)',
        'Method 4: structure only': 'method (re-run here)',
        'Method 4: structure + sequence': 'method (re-run here)'}
COLOR = {'Random': '#c99200', 'MMseqs2': '#7b5cd6', 'Oracle': '#2b2b28', 'Sequence alignment': '#eb6834',
         'Method 1: Rfam only': '#2a78d6', 'Method 1: Rfam + fallback': '#1baf7a',
         'Method 3: embedding (plain)': '#e87ba4', 'Method 3: embedding, standardised': '#c2407a',
         '4-mer composition': '#8a8a84',
         'Method 4: structure only': '#7fb8e8', 'Method 4: structure + sequence': '#1f5fa8'}


def first_ranked(candidates, method):
    rows = candidates[(candidates.method == method) & (candidates['rank'] == 1)]
    return rows.set_index('query_id').tm_score


def load_scores():
    local = pd.read_csv(os.path.join(ROOT, 'results', 'method1', 'candidates_local.csv'))
    order = list(dict.fromkeys(local.query_id))
    scores = {'Random': first_ranked(local, 'Random'), 'Sequence alignment': first_ranked(local, 'Sequence alignment')}
    m3 = os.path.join(ROOT, 'results', 'method3', 'candidates_local.csv')
    if os.path.exists(m3):
        scores['4-mer composition'] = first_ranked(pd.read_csv(m3), '4-mer composition (extra check)')
    m4 = os.path.join(ROOT, 'results', 'method4', 'candidates_local.csv')
    if os.path.exists(m4):
        m4 = pd.read_csv(m4)
        combined = [m for m in m4.method.unique() if m.startswith('Structure + sequence')][0]
        scores['Method 4: structure only'] = first_ranked(m4, 'Structure only')
        scores['Method 4: structure + sequence'] = first_ranked(m4, combined)
    mm = os.path.join(OUT, 'mmseqs2_candidates.csv')
    if os.path.exists(mm):
        scores['MMseqs2'] = first_ranked(pd.read_csv(mm), 'MMseqs2')
    oracle = pd.read_csv(os.path.join(OUT, 'oracle_best.csv')).set_index('query_id')
    scores['Oracle'] = oracle.tm_score
    # same 4-decimal rounding as the Oracle file, so ties are real ties
    return pd.DataFrame({k: v.loc[order] for k, v in scores.items()}).round(4), oracle


def ladder_chart(table, path):
    rows = table.sort_values('Mean TM, first-ranked')
    width, row_h, left, top = 680, 34, 220, 46
    height = top + row_h * len(rows) + 40
    x = lambda v: left + (width - left - 70) * v / 0.7  # noqa: E731
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
         f'font-family="Segoe UI, Arial, sans-serif" font-size="12">',
         f'<rect width="{width}" height="{height}" fill="white"/>',
         f'<text x="16" y="24" font-size="14" font-weight="600" fill="#2b2b28">'
         f'Mean TM-score of the #1 template, 166 test RNAs</text>']
    for tick in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        p.append(f'<line x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{top - 6}" y2="{height - 34}" stroke="#eeece6"/>'
                 f'<text x="{x(tick):.1f}" y="{height - 18}" text-anchor="middle" fill="#6f6e68">{tick:.1f}</text>')
    p.append(f'<line x1="{x(0.45):.1f}" x2="{x(0.45):.1f}" y1="{top - 6}" y2="{height - 34}" '
             f'stroke="#6f6e68" stroke-dasharray="4 3"/>'
             f'<text x="{x(0.45) + 4:.1f}" y="{top - 10}" fill="#6f6e68" font-size="11">0.45 = same fold</text>')
    for i, (name, row) in enumerate(rows.iterrows()):
        y = top + i * row_h
        v = row['Mean TM, first-ranked']
        p.append(f'<text x="{left - 10}" y="{y + 15}" text-anchor="end" fill="#2b2b28">{name}</text>'
                 f'<text x="{left - 10}" y="{y + 27}" text-anchor="end" fill="#6f6e68" font-size="10">{ROLE[name]}</text>'
                 f'<rect x="{x(0):.1f}" y="{y + 4}" width="{x(v) - x(0):.1f}" height="20" rx="3" fill="{COLOR[name]}"/>'
                 f'<text x="{x(v) + 6:.1f}" y="{y + 18}" fill="#2b2b28">{v:.3f}</text>')
    p.append('</svg>')
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(p))


def main():
    scores, oracle = load_scores()
    floor, ceiling = scores['Random'].mean(), scores['Oracle'].mean()
    table = pd.DataFrame({
        'Mean TM, first-ranked': scores.mean(),
        'Median TM, first-ranked': scores.median(),
        'Share TM >= 0.45': (scores >= 0.45).mean(),
    })
    for name, (mean, median, share) in NOTEBOOK_ROWS.items():
        table.loc[name] = [mean, median, share]
    table['Gap closed (Random=0%, Oracle=100%)'] = (table['Mean TM, first-ranked'] - floor) / (ceiling - floor)
    table['Role'] = [ROLE[n] for n in table.index]
    table = table.sort_values('Mean TM, first-ranked')
    table.round(3).to_csv(os.path.join(OUT, 'comparison.csv'))

    rng = np.random.default_rng(42)
    lines = []
    for method in [m for m in scores.columns if m not in ('Random', 'Oracle')]:
        lines.append(compare(scores[method].values, scores['Random'].values, f'{method} - Random', rng))
        lines.append(compare(scores['Oracle'].values, scores[method].values, f'Oracle - {method}', rng))
        if 'MMseqs2' in scores and method != 'MMseqs2':
            lines.append(compare(scores[method].values, scores['MMseqs2'].values, f'{method} - MMseqs2', rng))
    hit_oracle = (scores['Sequence alignment'] >= scores['Oracle'] - 1e-9).mean()
    lines.append(f'Sequence alignment #1 template is the Oracle template (or as good) for {hit_oracle:.1%} of queries')
    lines.append(f'Queries where some eligible template reaches TM >= 0.45 (Oracle): '
                 f'{(scores["Oracle"] >= 0.45).sum()} of {len(scores)}')
    with open(os.path.join(OUT, 'statistics.txt'), 'w') as handle:
        handle.write('\n'.join(lines) + '\n')
    scores.round(4).to_csv(os.path.join(OUT, 'per_query_first_ranked.csv'))

    md = ['| Method | Role | Mean TM (#1) | Median TM (#1) | Same fold (≥ 0.45) | Gap closed |', '|---|---|---|---|---|---|']
    for name, r in table.iterrows():
        median = '' if pd.isna(r['Median TM, first-ranked']) else f"{r['Median TM, first-ranked']:.3f}"
        md.append(f"| {name} | {r['Role']} | {r['Mean TM, first-ranked']:.3f} | {median} | "
                  f"{r['Share TM >= 0.45']:.1%} | {r['Gap closed (Random=0%, Oracle=100%)']:.0%} |")
    with open(os.path.join(OUT, 'comparison.md'), 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(md) + '\n')
    ladder_chart(table, os.path.join(OUT, 'chart_reference_ladder.svg'))
    print(table.round(3).to_string())
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
