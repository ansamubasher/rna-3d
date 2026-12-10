"""Statistics used in notebook Step 9, without scipy.

- bootstrap 95% CI of the mean paired difference (same as the notebook)
- Wilcoxon signed-rank p-value: exact for small n without ties (what scipy does), else the
  normal approximation with tie correction (scipy's fallback).
"""
import math
from itertools import product

import numpy as np


def _ranks(values):
    order = np.argsort(values, kind='stable')
    ranks = np.empty(len(values))
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def wilcoxon_p(differences):
    """Two-sided Wilcoxon signed-rank p-value. Zeros are dropped (scipy's default 'wilcox')."""
    d = np.asarray(differences, float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return float('nan')
    ranks = _ranks(np.abs(d))
    r_plus = ranks[d > 0].sum()
    r_minus = ranks[d < 0].sum()
    statistic = min(r_plus, r_minus)
    has_ties = len(np.unique(np.abs(d))) < n
    if n <= 50 and not has_ties:
        # exact distribution of the rank sum of positive signs
        counts = np.zeros(n * (n + 1) // 2 + 1)
        counts[0] = 1
        for k in range(1, n + 1):
            counts[k:] = counts[k:] + counts[:-k]   # add rank k with a + sign
        total = 2 ** n
        p = 2 * counts[:int(statistic) + 1].sum() / total
        return float(min(p, 1.0))
    mean = n * (n + 1) / 4
    _, tie_counts = np.unique(np.abs(d), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24 - (tie_counts ** 3 - tie_counts).sum() / 48
    z = (statistic - mean) / math.sqrt(var)
    return float(min(1.0, math.erfc(abs(z) / math.sqrt(2))))


def wilcoxon_p_bruteforce(differences):
    """Slow exact p-value by listing every sign pattern (used only in tests)."""
    d = np.asarray(differences, float)
    d = d[d != 0]
    ranks = _ranks(np.abs(d))
    observed = min(ranks[d > 0].sum(), ranks[d < 0].sum())
    hits = 0
    for signs in product((0, 1), repeat=len(d)):
        plus = sum(r for r, s in zip(ranks, signs) if s)
        if min(plus, ranks.sum() - plus) <= observed + 1e-9:
            hits += 1
    return hits / 2 ** len(d)


def compare(a, b, label, rng, n_boot=5000):
    """Same text as the notebook's compare()."""
    difference = np.asarray(a) - np.asarray(b)
    resampled = rng.choice(difference, size=(n_boot, len(difference)), replace=True).mean(1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    p_value = wilcoxon_p(difference)
    return (f'{label}: mean difference {difference.mean():+.4f}, 95% CI [{low:+.4f}, {high:+.4f}], '
            f'Wilcoxon p = {p_value:.3g}, better on {(difference > 0).sum()}, worse on {(difference < 0).sum()}, '
            f'tied on {(difference == 0).sum()} (n = {len(difference)})')
