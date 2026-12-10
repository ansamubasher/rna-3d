"""Sequence alignment and coordinate transfer (notebook Step 4)."""
import numpy as np
import pytest

from method1 import pipeline as P


def reference_score(q, t):
    """Plain-loop overlap alignment (free end gaps) - the textbook version."""
    m, n = len(q), len(t)
    H = np.zeros((m + 1, n + 1))
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            s = P.MATCH if q[i - 1] == t[j - 1] else P.MISMATCH
            H[i, j] = max(H[i - 1, j - 1] + s, H[i - 1, j] + P.GAP, H[i, j - 1] + P.GAP)
    return max(H[m].max(), H[:, n].max())


def score_of_pairs(query, template, qp, tp):
    """Score implied by the pairs that align() returns."""
    if len(qp) == 0:
        return 0.0
    s = sum(P.MATCH if query[a] == template[b] else P.MISMATCH for a, b in zip(qp, tp))
    s += P.GAP * (np.sum(np.diff(qp) - 1) + np.sum(np.diff(tp) - 1))       # internal gaps
    s += P.GAP * min(qp[0], tp[0])                                         # to the start edge
    s += P.GAP * min(len(query) - 1 - qp[-1], len(template) - 1 - tp[-1])  # to the end edge
    return s


def random_rna(rng, n):
    return ''.join(rng.choice(list('ACGU'), size=n))


def test_identical_sequences_align_fully():
    s = 'GGCAAUGAAGCGCGCACGUUGCC'
    qp, tp = P.align(s, s)
    assert list(qp) == list(range(len(s))) and list(tp) == list(range(len(s)))
    assert P.alignment_score(P.encode(s), P.encode(s)) == 2 * len(s)


def test_end_gaps_are_free():
    core = 'GCGGAUUUAGCUCAG'
    template = 'AAAAAAAA' + core + 'CCCCCC'
    assert P.alignment_score(P.encode(core), P.encode(template)) == 2 * len(core)
    qp, tp = P.align(core, template)
    assert list(tp) == list(range(8, 8 + len(core)))


@pytest.mark.parametrize('seed', range(40))
def test_fast_score_matches_textbook_dp(seed):
    rng = np.random.default_rng(seed)
    q, t = random_rna(rng, rng.integers(1, 25)), random_rna(rng, rng.integers(1, 25))
    assert P.alignment_score(P.encode(q), P.encode(t)) == pytest.approx(reference_score(q, t))


@pytest.mark.parametrize('seed', range(40))
def test_traceback_is_optimal_and_consistent(seed):
    rng = np.random.default_rng(100 + seed)
    q, t = random_rna(rng, rng.integers(2, 30)), random_rna(rng, rng.integers(2, 30))
    qp, tp = P.align(q, t)
    assert np.all(np.diff(qp) > 0) and np.all(np.diff(tp) > 0)   # pairs go strictly forward
    assert score_of_pairs(q, t, qp, tp) == pytest.approx(reference_score(q, t))


def test_unknown_letter_is_rejected():
    with pytest.raises(KeyError):
        P.encode('ACGT')


def test_transfer_copies_coordinates_and_reports_identity():
    template = 'ACGUACGU'
    xyz = np.arange(24, dtype=float).reshape(8, 3)
    xyz[2] = np.nan                                    # an unresolved template residue
    out, identity, coverage = P.transfer_coordinates('ACGUACGU', template, xyz)
    assert identity == 1.0
    assert np.isnan(out[2]).all()
    assert np.allclose(out[[0, 1, 3]], xyz[[0, 1, 3]])
    assert coverage == pytest.approx(7 / 8)


def test_transfer_with_mismatch():
    xyz = np.ones((4, 3))
    _, identity, coverage = P.transfer_coordinates('ACGA', 'ACGU', xyz)
    assert identity == pytest.approx(0.75) and coverage == 1.0
