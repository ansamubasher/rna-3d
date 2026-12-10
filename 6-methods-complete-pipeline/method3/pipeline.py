"""Method 3 (language-model embedding similarity) logic, copied from method3_final.ipynb so it can be tested.

Shared steps (data, leakage filter, alignment, TM-score) are identical to Method 1 and are reused from
method1.pipeline. This file holds only what is new in Method 3. Functions take their inputs as arguments
instead of reading notebook globals; the logic is unchanged.
"""
from itertools import product

import numpy as np

from method1.pipeline import leakage_filter

# ---------------------------------------------------------------- Step 6: cosine search


def load_embeddings(path, chain_ids):
    """Read ribonanzanet2_mean_l2.npz and return vectors in the order of chain_ids."""
    data = np.load(path, allow_pickle=False)
    order = {c: i for i, c in enumerate(data['chain_ids'].astype(str))}
    missing = [c for c in chain_ids if c not in order]
    assert not missing, f'{len(missing)} chains have no embedding, e.g. {missing[:3]}'
    V = data['vectors'][[order[c] for c in chain_ids]]
    assert np.allclose(np.linalg.norm(V, axis=1), 1, atol=1e-4), 'Vectors are not unit length.'
    return V


def retrieve_by_embedding(V, db, lib, query_vector, query_index=None, k=5):
    """Cosine similarity against the library. Unit vectors make this a dot product."""
    scores = V[lib] @ query_vector
    allowed = leakage_filter(db, query_index, lib)
    scores = np.where(allowed, scores, -np.inf)
    best = np.argsort(-scores, kind='stable')[:k]
    return [(int(lib[i]), float(scores[i])) for i in best if np.isfinite(scores[i])]


# ---------------------------------------------------------------- Step 9b: re-normalising the embeddings

VARIANTS = ['plain', 'centred', 'centred-top1', 'centred-top2', 'centred-top3', 'standardised']


def adjusted(V, lib, name):
    """Return a re-normalised copy of the embeddings. Statistics come from the library only."""
    X = V.astype(np.float64).copy()
    mean = X[lib].mean(0)
    if name.startswith('centred'):
        X = X - mean
        k = int(name[-1]) if name[-1].isdigit() else 0
        if k:
            _, _, vt = np.linalg.svd(X[lib], full_matrices=False)
            X = X - (X @ vt[:k].T) @ vt[:k]
    elif name == 'standardised':
        X = (X - mean) / X[lib].std(0)
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)


# ---------------------------------------------------------------- Step 10: family check

KMER_INDEX = {''.join(letters): i for i, letters in enumerate(product('ACGU', repeat=4))}


def kmer_vectors(sequences):
    """4-mer counts per sequence, L2-normalised (the notebook's 'simple 4-letter-word comparison')."""
    K = np.zeros((len(sequences), len(KMER_INDEX)), dtype=np.float32)
    for row, sequence in enumerate(sequences):
        for i in range(len(sequence) - 3):
            K[row, KMER_INDEX[sequence[i:i + 4]]] += 1
    norms = np.linalg.norm(K, axis=1, keepdims=True)
    return K / np.where(norms == 0, 1, norms)


def family_check(X, pdb_ids, families, ks=(1, 5)):
    """For each chain with a same-family partner in another PDB entry: is one in its top-k neighbours?

    Returns (hit rate per k, rate expected by chance per k, number of chains tested)."""
    hits = {k: [] for k in ks}
    expected = {k: [] for k in ks}
    for index in range(len(X)):
        allowed = pdb_ids != pdb_ids[index]
        same_family = (families == families[index]) & allowed
        if not same_family.any():
            continue
        ranked = np.argsort(-np.where(allowed, X @ X[index], -np.inf), kind='stable')[:max(ks)]
        rate = same_family.sum() / allowed.sum()
        for k in ks:
            hits[k].append(bool(same_family[ranked[:k]].any()))
            expected[k].append(1 - (1 - rate) ** k)
    tested = len(hits[ks[0]])
    return {k: float(np.mean(hits[k])) for k in ks}, {k: float(np.mean(expected[k])) for k in ks}, tested
