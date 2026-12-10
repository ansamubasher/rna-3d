"""Method 4: dot-bracket alignment, score mixing, weight choice and ranking, on made-up data."""
import numpy as np
import pandas as pd
import pytest

from method1 import pipeline as P
from method4 import pipeline as M
from test_retrieval import ROWS


def reference_structure_score(q, t):
    """Plain-loop version of the same end-gap-free alignment on ( ) . letters."""
    m, n = len(q), len(t)
    H = np.zeros((m + 1, n + 1))
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            s = P.MATCH if q[i - 1] == t[j - 1] else P.MISMATCH
            H[i, j] = max(H[i - 1, j - 1] + s, H[i - 1, j] + P.GAP, H[i, j - 1] + P.GAP)
    return max(H[m].max(), H[:, n].max())


def random_structure(rng, n):
    return ''.join(rng.choice(list('().'), size=n))


@pytest.mark.parametrize('seed', range(30))
def test_structure_score_matches_textbook_dp(seed):
    rng = np.random.default_rng(seed)
    q, t = random_structure(rng, rng.integers(1, 25)), random_structure(rng, rng.integers(1, 25))
    assert M.structure_score(M.encode_structure(q), M.encode_structure(t)) == pytest.approx(
        reference_structure_score(q, t))


def test_identical_fold_gets_perfect_score():
    s = '((((....))))..((...))'
    assert M.structure_score(M.encode_structure(s), M.encode_structure(s)) == 2 * len(s)


def test_structure_score_ignores_letters_of_the_sequence():
    """Two different sequences with the same fold must score as a perfect structural match."""
    fold = '(((...)))'
    assert M.structure_score(M.encode_structure(fold), M.encode_structure('...' + fold + '..')) == 2 * len(fold)


def test_unknown_symbol_is_rejected():
    with pytest.raises(KeyError):
        M.encode_structure('((..[[..))..]]')     # pseudoknot brackets are not in the alphabet


def test_combined_extremes_and_scale():
    seq_row, struct_row = np.array([10.0, 20.0, 5.0]), np.array([18.0, 2.0, 7.0])
    L = 10                                           # perfect self-score is 2 * 10 = 20
    assert np.allclose(M.combined(seq_row, struct_row, L, 0.0), seq_row / 20)
    assert np.allclose(M.combined(seq_row, struct_row, L, 1.0), struct_row / 20)
    assert np.allclose(M.combined(seq_row, struct_row, L, 0.25), 0.25 * struct_row / 20 + 0.75 * seq_row / 20)


def test_weight_zero_ranks_exactly_like_sequence_alignment():
    db = pd.DataFrame(ROWS, columns=['chain_id', 'pdb_id', 'family', 'split', 'release_date'])
    lib = np.where(db.split.values == 'train')[0]
    rng = np.random.default_rng(3)
    seq_row, struct_row = rng.normal(size=len(lib)), rng.normal(size=len(lib))
    by_seq = M.rank(db, lib, seq_row, 0, k=5)
    assert M.rank(db, lib, M.combined(seq_row, struct_row, 30, 0.0), 0, k=5) == by_seq
    assert M.rank(db, lib, M.combined(seq_row, struct_row, 30, 1.0), 0, k=5) == M.rank(db, lib, struct_row, 0, k=5)
    picked = {db.chain_id[i] for i in by_seq}
    assert not {'Q1_B', 'F1_A'} & picked             # leakage filter applied


def test_choose_weight_prefers_best_then_larger_weight():
    assert M.choose_weight([(0.0, 0.270), (0.25, 0.274), (0.5, 0.255)]) == 0.25
    assert M.choose_weight([(0.0, 0.3), (0.5, 0.3), (1.0, 0.1)]) == 0.5     # tie -> larger weight


def test_fold_rna_when_viennarna_is_installed():
    pytest.importorskip('RNA')
    structure, energy = M.fold_rna('GGGGAAACCCC')
    assert (structure, energy) == ('((((...))))', -4.5)           # the notebook's own test fold
    s, _ = M.fold_rna('CCUGGUAUUGCAGUACCUCCAGGU')
    assert s == '(((((.............))))).'                        # notebook Step 5 example (1A9N_Q)
