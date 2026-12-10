"""Build results/method1/RESULTS.md and SVG charts from the notebook numbers and the local re-run.

Run after `python -m method1.reproduce`:   python -m method1.report
"""
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), '..')
OUT = os.path.join(ROOT, 'results', 'method1')

# Printed by the Colab run of method1_rfam_infernal.ipynb (Step 9)
NOTEBOOK = pd.DataFrame({
    'Rfam + Infernal':                [56, 0.187, 0.000, 0.200, 0.241, 0.253, 0.769],
    'Rfam + Infernal, with fallback': [166, 0.298, 0.163, 0.333, 0.265, 0.283, 0.771],
    'Sequence alignment':             [166, 0.297, 0.162, 0.331, 0.265, 0.283, 0.768],
    'Random':                         [166, 0.098, 0.092, 0.148, 0.000, 0.030, 0.660],
}, index=['Queries with a template', 'Mean TM, first-ranked', 'Median TM, first-ranked',
          'Mean TM, best of 5 (oracle)', 'Share TM >= 0.45, first-ranked',
          'Share TM >= 0.45, best of 5 (oracle)', 'Mean identity, first-ranked']).T

COLORS = {'Rfam + Infernal': '#2a78d6', 'Rfam + Infernal, with fallback': '#1baf7a',
          'Sequence alignment': '#eb6834', 'Random': '#c99200'}
SHORT = {'Rfam + Infernal': 'Rfam only', 'Rfam + Infernal, with fallback': 'Rfam + fallback',
         'Sequence alignment': 'Sequence', 'Random': 'Random'}


def bar_chart(table, path, title):
    """Grouped bars: first-ranked and best-of-5 mean TM per method, with the 0.45 line."""
    width, height, left, top, bottom = 640, 330, 60, 40, 60
    plot_h = height - top - bottom
    methods = list(table.index)
    group_w = (width - left - 20) / len(methods)
    y = lambda v: top + plot_h * (1 - v / 0.5)  # noqa: E731  (axis 0 to 0.5)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
             f'font-family="Segoe UI, Arial, sans-serif" font-size="12">',
             f'<rect width="{width}" height="{height}" fill="white"/>',
             f'<text x="{left}" y="22" font-size="14" font-weight="600" fill="#2b2b28">{title}</text>']
    for tick in (0, 0.1, 0.2, 0.3, 0.4, 0.5):
        parts.append(f'<line x1="{left}" x2="{width - 20}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="#e7e5df"/>')
        parts.append(f'<text x="{left - 8}" y="{y(tick) + 4:.1f}" text-anchor="end" fill="#6f6e68">{tick:.1f}</text>')
    parts.append(f'<line x1="{left}" x2="{width - 20}" y1="{y(0.45):.1f}" y2="{y(0.45):.1f}" '
                 f'stroke="#6f6e68" stroke-dasharray="4 3"/>')
    parts.append(f'<text x="{width - 22}" y="{y(0.45) - 5:.1f}" text-anchor="end" fill="#6f6e68">'
                 f'0.45 = same fold</text>')
    for g, method in enumerate(methods):
        x0 = left + g * group_w + group_w * 0.18
        bar = group_w * 0.3
        for k, (column, opacity) in enumerate((('Mean TM, first-ranked', 1.0), ('Mean TM, best of 5 (oracle)', 0.45))):
            value = float(table.loc[method, column])
            x = x0 + k * (bar + 4)
            parts.append(f'<rect x="{x:.1f}" y="{y(value):.1f}" width="{bar:.1f}" height="{y(0) - y(value):.1f}" '
                         f'fill="{COLORS[method]}" fill-opacity="{opacity}" rx="2"/>')
            parts.append(f'<text x="{x + bar / 2:.1f}" y="{y(value) - 5:.1f}" text-anchor="middle" '
                         f'fill="#2b2b28" font-size="11">{value:.3f}</text>')
        parts.append(f'<text x="{x0 + bar + 2:.1f}" y="{height - bottom + 18}" text-anchor="middle" '
                     f'fill="#2b2b28">{SHORT[method]}</text>')
    legend_y = height - 18
    parts.append(f'<rect x="{left}" y="{legend_y - 10}" width="12" height="12" fill="#6f6e68"/>'
                 f'<text x="{left + 18}" y="{legend_y}" fill="#2b2b28">first-ranked (deployable)</text>'
                 f'<rect x="{left + 200}" y="{legend_y - 10}" width="12" height="12" fill="#6f6e68" fill-opacity="0.45"/>'
                 f'<text x="{left + 218}" y="{legend_y}" fill="#2b2b28">best of 5 (oracle upper bound)</text>')
    parts.append('</svg>')
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(parts))


def histogram(candidates, path):
    """How first-ranked TM-scores are spread, sequence alignment vs random (local re-run)."""
    first = candidates[candidates['rank'] == 1]
    width, height, left, top, bottom = 640, 300, 60, 40, 50
    bins = [i / 10 for i in range(11)]
    counts = {m: pd.cut(first[first.method == m].tm_score, bins, include_lowest=True).value_counts(sort=False).values
              for m in ('Sequence alignment', 'Random')}
    peak = max(max(c) for c in counts.values())
    plot_h, plot_w = height - top - bottom, width - left - 20
    bw = plot_w / 10
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
             f'font-family="Segoe UI, Arial, sans-serif" font-size="12">',
             f'<rect width="{width}" height="{height}" fill="white"/>',
             f'<text x="{left}" y="22" font-size="14" font-weight="600" fill="#2b2b28">'
             f'First-ranked TM-score, number of queries per range (166 queries)</text>']
    for b in range(10):
        for k, method in enumerate(('Sequence alignment', 'Random')):
            c = counts[method][b]
            h = plot_h * c / peak
            x = left + b * bw + 4 + k * (bw - 8) / 2
            parts.append(f'<rect x="{x:.1f}" y="{top + plot_h - h:.1f}" width="{(bw - 10) / 2:.1f}" height="{h:.1f}" '
                         f'fill="{COLORS[method]}" rx="2"/>')
            if c:
                parts.append(f'<text x="{x + (bw - 10) / 4:.1f}" y="{top + plot_h - h - 4:.1f}" '
                             f'text-anchor="middle" font-size="10" fill="#2b2b28">{c}</text>')
        parts.append(f'<text x="{left + b * bw + bw / 2:.1f}" y="{top + plot_h + 16}" text-anchor="middle" '
                     f'fill="#6f6e68" font-size="11">{bins[b]:.1f}-{bins[b + 1]:.1f}</text>')
    parts.append(f'<line x1="{left}" x2="{width - 20}" y1="{top + plot_h}" y2="{top + plot_h}" stroke="#6f6e68"/>')
    ly = height - 12
    parts.append(f'<rect x="{left}" y="{ly - 10}" width="12" height="12" fill="{COLORS["Sequence alignment"]}"/>'
                 f'<text x="{left + 18}" y="{ly}" fill="#2b2b28">Sequence alignment</text>'
                 f'<rect x="{left + 170}" y="{ly - 10}" width="12" height="12" fill="{COLORS["Random"]}"/>'
                 f'<text x="{left + 188}" y="{ly}" fill="#2b2b28">Random</text>')
    parts.append('</svg>')
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(parts))


def main():
    local = pd.read_csv(os.path.join(OUT, 'summary_local.csv'), index_col=0)
    candidates = pd.read_csv(os.path.join(OUT, 'candidates_local.csv'))
    bar_chart(NOTEBOOK, os.path.join(OUT, 'chart_mean_tm.svg'), 'Mean TM-score on the 166 test RNAs (Colab run)')
    histogram(candidates, os.path.join(OUT, 'chart_tm_spread.svg'))

    rows = []
    for method in local.index:
        for column in NOTEBOOK.columns:
            a, b = NOTEBOOK.loc[method, column], local.loc[method, column]
            rows.append(f'| {method} | {column} | {a:g} | {b:g} | {"✅" if abs(a - b) < 0.0015 else "❌"} |')
    with open(os.path.join(OUT, 'verification_table.md'), 'w', encoding='utf-8') as handle:
        handle.write('| Method | Number | Colab notebook | Re-run here | Same? |\n|---|---|---|---|---|\n')
        handle.write('\n'.join(rows) + '\n')
    print('\n'.join(rows).replace('✅', 'SAME').replace('❌', 'DIFFERENT'))


if __name__ == '__main__':
    main()
