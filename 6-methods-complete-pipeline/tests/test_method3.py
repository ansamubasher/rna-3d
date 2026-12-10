"""Method 3: cosine retrieval, embedding re-normalisation and the family check, on made-up data."""
import numpy as np
import pandas as pd
import pytest

from method3 import pipeline as M
from test_retrieval import ROWS


@pytest.fixture
def toy():
    db = pd.DataFrame(ROWS, columns=['chain_id', 'pdb_id', 'family', 'split', 'release_date'])
    lib = np.where(db.split.values == 'train')[0]
    rng = np.random.default_rng(0)
    V = rng.normal(size=(len(db), 8))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    return db, lib, V


def test_cosine_retrieval_ranks_by_dot_product_and_skips_leaks(toy):
    db, lib, V = toy
    V = V.copy()
    V[1] = V[0]                          # Q1_B: identical vector but same PDB entry -> must not be returned
    V[2] = V[0]                          # F1_A: identical vector but same team family -> must not be returned
    picked = M.retrieve_by_embedding(V, db, lib, V[0], 0, k=6)
    names = [db.chain_id[i] for i, _ in picked]
    assert 'Q1_B' not in names and 'F1_A' not in names and len(names) == 6
    scores = [s for _, s in picked]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == pytest.approx(float(V[picked[0][0]] @ V[0]))


def test_new_sequence_uses_whole_library(toy):
    db, lib, V = toy
    assert len(M.retrieve_by_embedding(V, db, lib, V[0], None, k=50)) == len(lib)


@pytest.mark.parametrize('name', M.VARIANTS)
def test_adjusted_vectors_are_unit_length(toy, name):
    db, lib, V = toy
    X = M.adjusted(V, lib, name)
    assert X.shape == V.shape
    assert np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-5)


def test_plain_changes_nothing(toy):
    db, lib, V = toy
    assert np.allclose(M.adjusted(V, lib, 'plain'), V, atol=1e-6)


def test_centred_top_k_removes_the_main_directions(toy):
    db, lib, V = toy
    centred = V - V[lib].mean(0)
    _, _, vt = np.linalg.svd(centred[lib], full_matrices=False)
    X = M.adjusted(V, lib, 'centred-top2')
    assert np.allclose(X @ vt[:2].T, 0, atol=1e-5)          # nothing left along the 2 removed directions


def test_statistics_come_from_library_only(toy):
    """Changing a test chain's vector must not change any other chain's adjusted vector (no test leakage)."""
    db, lib, V = toy
    changed = V.copy()
    changed[0] = -changed[0]                                   # chain 0 is the test query
    for name in M.VARIANTS:
        a, b = M.adjusted(V, lib, name), M.adjusted(changed, lib, name)
        assert np.allclose(a[1:], b[1:], atol=1e-6), name


def test_standardised_matches_formula(toy):
    db, lib, V = toy
    Z = (V - V[lib].mean(0)) / V[lib].std(0)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    assert np.allclose(M.adjusted(V, lib, 'standardised'), Z, atol=1e-5)


def test_kmer_vectors():
    K = M.kmer_vectors(['AAAAA', 'ACGU', 'ACG'])
    assert K.shape == (3, 256)
    assert K[0, M.KMER_INDEX['AAAA']] == pytest.approx(1.0)   # two AAAA words, normalised to 1
    assert K[1, M.KMER_INDEX['ACGU']] == pytest.approx(1.0)
    assert not K[2].any()                                     # shorter than 4 letters -> zero vector, no crash


def test_family_check_counts_hits_and_chance():
    # 4 chains: 0 and 2 share a family; 1 and 3 share a family; each chain is its own PDB entry
    X = np.array([[1, 0], [0, 1], [0.9, 0.1], [0.1, 0.9]], dtype=float)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    hits, chance, tested = M.family_check(X, np.array(['a', 'b', 'c', 'd']), np.array([1, 2, 1, 2]), ks=(1,))
    assert tested == 4 and hits[1] == 1.0
    assert chance[1] == pytest.approx(1 / 3)                  # 1 same-family chain out of 3 others


def test_family_check_ignores_same_pdb_partners():
    X = np.eye(3)
    hits, _, tested = M.family_check(X, np.array(['a', 'a', 'b']), np.array([1, 1, 2]), ks=(1,))
    assert tested == 0                                        # the only family partner is in the same PDB entry


def test_load_embeddings_checks_order_and_length(tmp_path):
    vectors = np.eye(3, dtype=np.float32)
    path = tmp_path / 'e.npz'
    np.savez(path, chain_ids=np.array(['B', 'A', 'C']), vectors=vectors)
    V = M.load_embeddings(path, ['A', 'B', 'C'])
    assert np.allclose(V, vectors[[1, 0, 2]])
    with pytest.raises(AssertionError):
        M.load_embeddings(path, ['A', 'Z'])
