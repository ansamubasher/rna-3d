"""A pure-Python copy of US-align's TM-score for the notebook's settings.

The notebook calls:  USalign model.pdb truth.pdb -mol RNA -atom " C1'" -TMscore 1 -outfmt 2
and reads column TM2 (normalized by the truth structure).

With -TMscore 1, residues with the same residue number are paired (no structural alignment),
and US-align searches for the superposition that maximizes TM-score (its TMscore8_search routine:
seed fragments of length L, L/2, L/4 ... 4 at every start, then 20 refinement rounds).
This file repeats that search with numpy, so we can check scores without downloading US-align.
"""
import numpy as np


def d0_rna(length):
    """US-align d0 for RNA (parameter_set4final, mol_type > 0)."""
    if length <= 11:
        d0 = 0.3
    elif length <= 15:
        d0 = 0.4
    elif length <= 19:
        d0 = 0.5
    elif length <= 23:
        d0 = 0.6
    elif length < 30:
        d0 = 0.7
    else:
        d0 = 0.6 * np.sqrt(length - 0.5) - 2.5
    return max(d0, 0.5)


def _kabsch(X, Y, W):
    """Best rotation for many weight masks at once. X, Y: (N, 3); W: (S, N) 0/1. Returns R (S,3,3), cx, cy."""
    n = W.sum(1, keepdims=True)
    cx = W @ X / n
    cy = W @ Y / n
    outer = (X[:, :, None] * Y[:, None, :]).reshape(len(X), 9)
    cov = (W @ outer).reshape(-1, 3, 3) - n[:, :, None] * cx[:, :, None] * cy[:, None, :]
    U, _, Vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(Vt.transpose(0, 2, 1) @ U.transpose(0, 2, 1)))
    D = np.tile(np.eye(3), (len(W), 1, 1))
    D[:, 2, 2] = d
    R = Vt.transpose(0, 2, 1) @ D @ U.transpose(0, 2, 1)
    return R, cx, cy


def _distances2(X, Y, R, cx, cy):
    moved = np.einsum('sij,nj->sni', R, X) - np.einsum('sij,sj->si', R, cx)[:, None, :] + cy[:, None, :]
    return ((moved - Y[None]) ** 2).sum(-1)


def _score(d2, cut, d0, lnorm):
    """US-align score_fun8: TM-score of each row plus the pairs closer than `cut` (at least 3)."""
    score = (1.0 / (1.0 + d2 / d0 ** 2)).sum(1) / lnorm
    mask = d2 < cut ** 2
    n_ali = d2.shape[1]
    for row in np.where(mask.sum(1) < 3)[0]:
        if n_ali <= 3:
            break
        extra = 0
        while mask[row].sum() < 3:
            extra += 1
            mask[row] = d2[row] < (cut + 0.5 * extra) ** 2
    return score, mask


def tm_score_pairs(X, Y, lnorm, d0=None, n_it=20, chunk=512):
    """Max TM-score over superpositions for paired points X[i] <-> Y[i]."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    n = len(X)
    if n < 3:
        return 0.0
    d0 = d0_rna(lnorm) if d0 is None else d0
    d0_search = min(max(d0, 4.5), 8.0)
    min_len = min(4, n)
    lengths = []
    for i in range(5):
        L = int(n / 2 ** i)
        if L <= min_len:
            lengths.append(min_len)
            break
        lengths.append(L)
    else:
        lengths.append(min_len)

    best = -1.0
    for L in lengths:
        starts = np.arange(n - L + 1)
        for begin in range(0, len(starts), chunk):
            s = starts[begin:begin + chunk]
            W = np.zeros((len(s), n))
            for row, start in enumerate(s):
                W[row, start:start + L] = 1.0
            R, cx, cy = _kabsch(X, Y, W)
            score, mask = _score(_distances2(X, Y, R, cx, cy), d0_search - 1, d0, lnorm)
            best = max(best, score.max())
            for _ in range(n_it):
                R, cx, cy = _kabsch(X, Y, mask.astype(float))
                score, new_mask = _score(_distances2(X, Y, R, cx, cy), d0_search + 1, d0, lnorm)
                best = max(best, score.max())
                if np.array_equal(new_mask, mask):
                    break
                mask = new_mask
    return float(best)


def tm_score(model, truth):
    """Same contract as the notebook's tm_score(): position-by-position pairing,
    normalized by the number of resolved residues in the truth structure."""
    model = np.round(np.asarray(model, float), 3)   # the PDB file keeps 3 decimals
    truth = np.round(np.asarray(truth, float), 3)
    if np.isfinite(model[:, 0]).sum() < 3:
        return 0.0
    lnorm = int(np.isfinite(truth[:, 0]).sum())
    both = np.isfinite(model[:, 0]) & np.isfinite(truth[:, 0])
    if both.sum() < 3 or lnorm == 0:
        return 0.0
    return tm_score_pairs(model[both], truth[both], lnorm)
