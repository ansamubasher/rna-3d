"""Oracle (upper reference): for every test query, score EVERY eligible library template and keep the best.

Eligible = passes the same leakage filter as all methods (not itself, not the same PDB entry,
not the same team family). Each template is used the same way as in the methods: align the
sequences, copy the C1' coordinates, and compute TM-score against the true structure.
So the Oracle is the best result any retrieval method could get from this library with this pipeline.

Usage:  python -m baselines.oracle            (about 15-30 minutes on 20 cores)
Output: results/baselines/oracle_all_pairs.csv.gz  (every query-template score)
        results/baselines/oracle_best.csv          (the best template per query)
"""
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

from multiprocessing import Pool  # noqa: E402

import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from method1 import pipeline as P  # noqa: E402
from method1.tmscore import tm_score  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'baselines')
_DATA = None


def _init():
    global _DATA
    _DATA = P.load_data(P.DATA_DIR)


def score_query(query_index):
    db, SEQ, COORDS, LIB, _ = _DATA
    qid = db.chain_id[query_index]
    rows = []
    for ti in LIB[P.leakage_filter(db, query_index, LIB)]:
        tid = db.chain_id[ti]
        xyz, identity, coverage = P.transfer_coordinates(SEQ[qid], SEQ[tid], COORDS[tid])
        rows.append((qid, tid, round(identity, 4), round(coverage, 4), round(tm_score(xyz, COORDS[qid]), 4)))
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    db, SEQ, COORDS, LIB, QUERIES = P.load_data(P.DATA_DIR)
    # longest queries first, so the slow ones do not finish last
    order = sorted(QUERIES, key=lambda q: -len(SEQ[db.chain_id[q]]))
    rows, started = [], time.time()
    with Pool(max(1, (os.cpu_count() or 2) - 2), initializer=_init) as pool:
        for n, result in enumerate(pool.imap_unordered(score_query, order), 1):
            rows += result
            if n % 10 == 0 or n == len(order):
                print(f'oracle {n}/{len(order)} queries, {time.time() - started:.0f} s', flush=True)
    pairs = pd.DataFrame(rows, columns=['query_id', 'template_id', 'identity', 'coverage', 'tm_score'])
    pairs.to_csv(os.path.join(OUT, 'oracle_all_pairs.csv.gz'), index=False)
    best = pairs.sort_values(['query_id', 'tm_score'], ascending=[True, False]).groupby('query_id').head(1)
    best.to_csv(os.path.join(OUT, 'oracle_best.csv'), index=False)
    print(f'pairs scored: {len(pairs)}; mean oracle TM: {best.tm_score.mean():.3f}; '
          f'share >= 0.45: {(best.tm_score >= 0.45).mean():.3f}', flush=True)


if __name__ == '__main__':
    main()
