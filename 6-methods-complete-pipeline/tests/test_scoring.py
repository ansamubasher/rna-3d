"""TM-score copy, PDB writer, gap filling and statistics."""
import numpy as np
import pytest

from method1 import pipeline as P
from method1.stats import wilcoxon_p, wilcoxon_p_bruteforce
from method1.tmscore import d0_rna, tm_score

from conftest import needs_data


def helix(n, seed=0):
    t = np.arange(n) * 0.6
    rng = np.random.default_rng(seed)
    return np.c_[9 * np.cos(t), 9 * np.sin(t), 2.8 * t] + rng.normal(0, 0.3, (n, 3))


def random_rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_d0_table_matches_usalign_rna():
    assert d0_rna(10) == 0.5 and d0_rna(20) == 0.6 and d0_rna(25) == 0.7
    assert d0_rna(100) == pytest.approx(0.6 * np.sqrt(99.5) - 2.5)


@pytest.mark.parametrize('seed', range(3))
def test_identical_structure_scores_one_after_rotation(seed):
    truth = helix(60, seed)
    model = truth @ random_rotation(seed).T + [10, -5, 3]
    assert tm_score(model, truth) == pytest.approx(1.0, abs=1e-4)


def test_noise_lowers_score_and_stays_in_range():
    truth = helix(80)
    noisy = truth + np.random.default_rng(1).normal(0, 3, truth.shape)
    score = tm_score(noisy, truth)
    assert 0 < score < 0.9


def test_missing_model_residues_count_against_the_model():
    truth = helix(80)
    half = truth.copy()
    half[40:] = np.nan
    assert tm_score(half, truth) == pytest.approx(0.5, abs=1e-3)   # normalized by the 80 truth residues


def test_unresolved_truth_residues_are_ignored():
    truth = helix(80)
    truth[:10] = np.nan
    assert tm_score(helix(80), truth) == pytest.approx(1.0, abs=1e-3)


def test_fewer_than_three_atoms_scores_zero():
    model = np.full((30, 3), np.nan)
    model[:2] = 0
    assert tm_score(model, helix(30)) == 0.0


@needs_data
def test_matches_usalign_on_notebook_example(data):
    """The notebook printed these US-align TM-scores for query 1H3E_B (Step 8)."""
    db, SEQ, COORDS, LIB, QUERIES = data
    expected = {'4V8F_BB': 0.549, '6K0B_V': 0.476, '1WZ2_D': 0.549, '6Z6M_CC': 0.527, '9C3I_A': 0.472}
    for template, value in expected.items():
        xyz, _, _ = P.transfer_coordinates(SEQ['1H3E_B'], SEQ[template], COORDS[template])
        assert round(tm_score(xyz, COORDS['1H3E_B']), 3) == value


def test_pdb_writer_round_trip(tmp_path):
    xyz = helix(12)
    xyz[3] = np.nan
    path = tmp_path / 'm.pdb'
    P.write_c1_pdb(path, xyz)
    atoms = P.read_c1_atoms(path)
    assert sorted(atoms) == [(i + 1, '') for i in range(12) if i != 3]
    assert np.allclose(atoms[(1, '')], xyz[0], atol=1e-3)


def test_fill_gaps():
    xyz = helix(20)
    xyz[[0, 1, 8, 9, 19]] = np.nan
    filled = P.fill_gaps(xyz)
    known = np.isfinite(xyz[:, 0])
    assert np.isfinite(filled).all()
    assert np.allclose(filled[known], xyz[known])
    assert np.linalg.norm(filled[0] - filled[1]) == pytest.approx(P.RISE)   # straight extension at the ends
    assert (P.fill_gaps(np.full((5, 3), np.nan)) == 0).all()
    one = np.full((4, 3), np.nan)
    one[1] = [1, 2, 3]
    assert np.isfinite(P.fill_gaps(one)).all()


@pytest.mark.parametrize('seed', range(15))
def test_wilcoxon_exact_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    d = rng.normal(0.01, 0.05, rng.integers(3, 13))
    assert wilcoxon_p(d) == pytest.approx(wilcoxon_p_bruteforce(d))


def test_wilcoxon_drops_zeros_and_known_values():
    assert wilcoxon_p([0, 0, 1, 2, 3, 4, 5]) == pytest.approx(0.0625)   # 2 / 2**5
    assert np.isnan(wilcoxon_p([0, 0]))
    assert wilcoxon_p([1, -2, 3, -4]) == wilcoxon_p([-1, 2, -3, 4])     # two-sided: sign flip changes nothing
