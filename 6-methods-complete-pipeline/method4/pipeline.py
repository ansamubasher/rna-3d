"""Method 4 (secondary-structure-aware similarity, ViennaRNA) logic, copied from
Copy_of_method4_secondary_structure.ipynb so it can be tested.

Shared steps (data, leakage filter, alignment, TM-score) are identical to Method 1 and come from
method1.pipeline. Only what is new in Method 4 is here. Logic unchanged; inputs are arguments.
"""
import numpy as np

from method1.pipeline import GAP, MATCH, MISMATCH, leakage_filter

# ---------------------------------------------------------------- Step 5: folding


def fold_rna(sequence):
    """Minimum free energy secondary structure from ViennaRNA: returns (dot-bracket, kcal/mol)."""
    import RNA   # ViennaRNA; imported here so the rest works without it
    structure, energy = RNA.fold_compound(sequence).mfe()
    return structure, float(energy)


# ---------------------------------------------------------------- Step 6: structure similarity

DOT = {'(': 0, ')': 1, '.': 2}
STRUCT_SCORES = np.full((3, 3), MISMATCH)
np.fill_diagonal(STRUCT_SCORES, MATCH)


def encode_structure(structure):
    return np.array([DOT[c] for c in structure], dtype=np.int8)


def structure_score(q, t):
    """The same end-gap-free alignment as the sequence baseline, but on the dot-bracket letters ( ) and ."""
    n = len(t)
    columns = np.arange(n + 1) * GAP
    previous = np.zeros(n + 1)
    best = 0.0
    for letter in q:
        step = np.maximum(previous[:-1] + STRUCT_SCORES[letter, t], previous[1:] + GAP)
        current = np.maximum.accumulate(np.r_[0.0, step] - columns) + columns
        best = max(best, current[-1])
        previous = current
    return max(best, previous.max())


# ---------------------------------------------------------------- Step 7: mixing structure and sequence

WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]


def combined(seq_row, struct_row, query_length, w):
    """Both scores are divided by the query's perfect self-score, so they are on the same scale."""
    perfect = MATCH * query_length
    return w * struct_row / perfect + (1 - w) * seq_row / perfect


def rank(db, lib, scores, query_index, k=5):
    scores = np.where(leakage_filter(db, query_index, lib), scores, -np.inf)
    order = np.argsort(-scores, kind='stable')[:k]
    return [int(lib[i]) for i in order if np.isfinite(scores[i])]


def choose_weight(choice):
    """Best validation score; on a tie the larger structure weight wins (the notebook's rule)."""
    return max(choice, key=lambda item: (item[1], item[0]))[0]
