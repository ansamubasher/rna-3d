"""Re-run Method 4 (Copy_of_method4_secondary_structure.ipynb) on this computer.

Usage:  python -m method4.reproduce
Needs ViennaRNA (pip install ViennaRNA==2.8.0, same version as the notebook).
Steps: fold all chains, score structures (test + validation) and sequences (validation), choose the
structure weight on validation, then score 4 methods on the 166 test RNAs. Uses all CPU cores.
"""
import os
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from method1 import pipeline as P  # noqa: E402
from method1.stats import compare  # noqa: E402
from method1.tmscore import tm_score  # noqa: E402
from method4 import pipeline as M  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..')
OUT = os.path.join(ROOT, 'results', 'method4')
KS = 5
_W = {}


def _init(library_struct, library_seq):
    _W['struct'], _W['seq'] = library_struct, library_seq


def _row(job):
    kind, encoded = job
    if kind == 'struct':
        return [M.structure_score(encoded, t) for t in _W['struct']]
    return [P.alignment_score(encoded, t) for t in _W['seq']]


def matrix(pool, kind, encoded_queries):
    return np.array(pool.map(_row, [(kind, q) for q in encoded_queries], chunksize=1), dtype=np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    started = time.time()
    db, SEQ, COORDS, LIB, QUERIES = P.load_data(P.DATA_DIR)
    VALIDATION = np.where((db.split.values == 'val') & (~db.borderline.values.astype(bool)))[0]

    import RNA
    folds = pd.DataFrame([{'chain_id': c, **dict(zip(('structure', 'mfe'), M.fold_rna(SEQ[c])))}
                          for c in db.sort_values('length').chain_id])
    folds.to_csv(os.path.join(OUT, 'vienna_mfe_structures.csv'), index=False)
    STRUCT = dict(zip(folds.chain_id, folds.structure))
    paired = np.mean([1 - STRUCT[c].count('.') / len(STRUCT[c]) for c in db.chain_id])
    example = db.chain_id[QUERIES[0]]
    print(f'ViennaRNA {RNA.__version__}: folded {len(folds)} in {time.time() - started:.0f} s, '
          f'paired share {paired:.2f}; {example} {STRUCT[example]}', flush=True)

    library_struct = [M.encode_structure(STRUCT[db.chain_id[i]]) for i in LIB]
    library_seq = [P.encode(SEQ[db.chain_id[i]]) for i in LIB]
    with Pool(max(1, (os.cpu_count() or 2) - 2), initializer=_init, initargs=(library_struct, library_seq)) as pool:
        test_struct = matrix(pool, 'struct', [M.encode_structure(STRUCT[db.chain_id[q]]) for q in QUERIES])
        val_struct = matrix(pool, 'struct', [M.encode_structure(STRUCT[db.chain_id[q]]) for q in VALIDATION])
        val_seq = matrix(pool, 'seq', [P.encode(SEQ[db.chain_id[q]]) for q in VALIDATION])
    seq_scores = np.load(os.path.join(ROOT, 'results', 'method1', 'sequence_scores.npz'))['scores']
    print(f'score matrices done, {time.time() - started:.0f} s', flush=True)

    def tm_of(qi, ti):
        qid = db.chain_id[qi]
        xyz, _, _ = P.transfer_coordinates(SEQ[qid], SEQ[db.chain_id[ti]], COORDS[db.chain_id[ti]])
        return tm_score(xyz, COORDS[qid])

    choice = []
    for w in M.WEIGHTS:
        first = [tm_of(q, M.rank(db, LIB, M.combined(val_seq[r], val_struct[r], len(SEQ[db.chain_id[q]]), w), q, 1)[0])
                 for r, q in enumerate(VALIDATION)]
        choice.append((w, float(np.mean(first))))
        print(f'validation weight {w:.2f}: first-ranked mean TM {np.mean(first):.3f}', flush=True)
    best_w = M.choose_weight(choice)
    pd.DataFrame(choice, columns=['structure_weight', 'validation_first_ranked_mean_tm']).round(4).to_csv(
        os.path.join(OUT, 'weight_validation.csv'), index=False)

    STRUCT_ONLY, COMBINED = 'Structure only', f'Structure + sequence (weight {best_w})'
    methods = [STRUCT_ONLY, COMBINED, 'Sequence alignment', 'Random']
    rng = np.random.default_rng(42)

    def ranked(method, row, qi):
        L = len(SEQ[db.chain_id[qi]])
        if method == STRUCT_ONLY:
            return M.rank(db, LIB, M.combined(seq_scores[row], test_struct[row], L, 1.0), qi, KS)
        if method == COMBINED:
            return M.rank(db, LIB, M.combined(seq_scores[row], test_struct[row], L, best_w), qi, KS)
        if method == 'Sequence alignment':
            return M.rank(db, LIB, seq_scores[row].astype(float), qi, KS)
        return [int(i) for i in rng.choice(LIB[P.leakage_filter(db, qi, LIB)], size=KS, replace=False)]

    records = []
    for row, qi in enumerate(QUERIES):
        qid = db.chain_id[qi]
        for method in methods:
            for r, ti in enumerate(ranked(method, row, qi), 1):
                tid = db.chain_id[ti]
                xyz, identity, coverage = P.transfer_coordinates(SEQ[qid], SEQ[tid], COORDS[tid])
                records.append({'query_id': qid, 'method': method, 'rank': r, 'template_id': tid,
                                'identity': identity, 'coverage': coverage, 'tm_score': tm_score(xyz, COORDS[qid])})
    candidates = pd.DataFrame(records)
    candidates.to_csv(os.path.join(OUT, 'candidates_local.csv'), index=False)
    order = [db.chain_id[q] for q in QUERIES]
    top1 = candidates[candidates['rank'] == 1].pivot(index='query_id', columns='method', values='tm_score').loc[order]
    best5 = candidates.groupby(['query_id', 'method']).tm_score.max().unstack().loc[order]
    first = candidates[candidates['rank'] == 1]
    summary = pd.DataFrame({
        'Mean TM, first-ranked': top1.mean(), 'Median TM, first-ranked': top1.median(),
        'Mean TM, best of 5 (oracle)': best5.mean(),
        'Share TM >= 0.45, first-ranked': (top1 >= 0.45).mean(),
        'Share TM >= 0.45, best of 5 (oracle)': (best5 >= 0.45).mean(),
        'Mean coverage, first-ranked': first.groupby('method').coverage.mean(),
        'Mean identity, first-ranked': first.groupby('method').identity.mean(),
    }).loc[methods].round(3)
    summary.to_csv(os.path.join(OUT, 'summary_local.csv'))

    lines = [f'Chosen structure weight on validation: {best_w}']
    for label, table in (('first-ranked', top1), ('best-of-5 oracle', best5)):
        for method in (STRUCT_ONLY, COMBINED):
            lines.append(compare(table[method].values, table['Sequence alignment'].values,
                                 f'{label}, {method} - sequence alignment', rng))
            lines.append(compare(table[method].values, table['Random'].values, f'{label}, {method} - random', rng))
    for method in (STRUCT_ONLY, COMBINED):
        missed = ((best5[method] >= 0.45) & (best5['Sequence alignment'] < 0.45)).sum()
        lines.append(f'Same-fold template (best-of-5) found by {method} but not by sequence alignment: '
                     f'{missed} of {len(order)}')
    with open(os.path.join(OUT, 'statistics_local.txt'), 'w') as handle:
        handle.write('\n'.join(lines) + '\n')
    print(summary.T.to_string())
    print('\n'.join(lines))
    print(f'done in {time.time() - started:.0f} s')


if __name__ == '__main__':
    main()
