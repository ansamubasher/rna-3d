"""Re-run notebook Steps 3, 5, 9 and 11 on this computer and save the results.

Usage:
    python -m method1.reproduce                      # sequence + random baselines only
    python -m method1.reproduce --hits rfam_hits.csv # also the two Rfam methods

cmscan (Infernal) only runs on Linux/macOS, so the Rfam labels come from the notebook's
rfam_hits.csv (or a folder of .tblout files). Everything else is computed here.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd

from method1 import pipeline as P
from method1.stats import compare
from method1.tmscore import tm_score

ROOT = os.path.join(os.path.dirname(__file__), '..')
OUT = os.path.join(ROOT, 'results', 'method1')
KS = 5


def sequence_scores(db, seq, lib, queries, cache):
    if os.path.exists(cache):
        saved = np.load(cache)
        if np.array_equal(saved['queries'], queries):
            return saved['scores']
    encoded = [P.encode(seq[db.chain_id[i]]) for i in lib]
    scores = np.zeros((len(queries), len(lib)), dtype=np.float32)
    started = time.time()
    for row, qi in enumerate(queries):
        q = P.encode(db.sequence[qi])
        scores[row] = [P.alignment_score(q, t) for t in encoded]
        if (row + 1) % 25 == 0 or row + 1 == len(queries):
            print(f'  sequence scores {row + 1}/{len(queries)}, {time.time() - started:.0f} s', flush=True)
    np.savez(cache, scores=scores, queries=queries)
    return scores


def load_hits(path):
    if os.path.isdir(path):
        rows = []
        for f in sorted(glob.glob(f'{path}/*.tblout')):
            rows += P.read_tblout(f)
        return P.filter_hits(pd.DataFrame(rows))
    return pd.read_csv(path)   # rfam_hits.csv is already filtered by the notebook


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hits', help='rfam_hits.csv from the notebook, or a folder of .tblout files')
    parser.add_argument('--data', default=P.DATA_DIR)
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)

    db, SEQ, COORDS, LIB, QUERIES = P.load_data(args.data)
    facts = {'chains': len(db), 'splits': db.split.value_counts().to_dict(), 'library': len(LIB),
             'queries': len(QUERIES),
             'team_families_shared_train_test': len(set(db.family[LIB]) & set(db.family[db.split == 'test']))}
    print(json.dumps(facts))

    scores = sequence_scores(db, SEQ, LIB, QUERIES, os.path.join(OUT, 'sequence_scores.npz'))

    rfam_of = {}
    methods = ['Sequence alignment', 'Random']
    if args.hits:
        hits = load_hits(args.hits)
        rfam_of = P.families_by_chain(hits)
        methods = ['Rfam + Infernal', 'Rfam + Infernal, with fallback'] + methods

    rng = np.random.default_rng(42)       # same seed and same call order as the notebook

    def ranked(method, row, qi):
        if method == 'Rfam + Infernal':
            return P.retrieve_rfam(db, LIB, scores[row], qi, rfam_of, KS)
        if method == 'Rfam + Infernal, with fallback':
            return P.retrieve_rfam(db, LIB, scores[row], qi, rfam_of, KS, fallback=True)
        allowed = P.leakage_filter(db, qi, LIB)
        if method == 'Sequence alignment':
            return P.rank_by_sequence(scores[row], LIB, allowed, KS)
        return [int(i) for i in rng.choice(LIB[allowed], size=KS, replace=False)]

    records = []
    started = time.time()
    for row, qi in enumerate(QUERIES):
        qid = db.chain_id[qi]
        for method in methods:
            templates = ranked(method, row, qi)
            if not templates:
                records.append({'query_id': qid, 'method': method, 'rank': 1, 'template_id': None,
                                'identity': 0.0, 'coverage': 0.0, 'tm_score': 0.0})
            for rank, ti in enumerate(templates, 1):
                tid = db.chain_id[ti]
                xyz, identity, coverage = P.transfer_coordinates(SEQ[qid], SEQ[tid], COORDS[tid])
                records.append({'query_id': qid, 'method': method, 'rank': rank, 'template_id': tid,
                                'identity': identity, 'coverage': coverage,
                                'tm_score': tm_score(xyz, COORDS[qid])})
        if (row + 1) % 25 == 0 or row + 1 == len(QUERIES):
            print(f'  scored {row + 1}/{len(QUERIES)} queries, {time.time() - started:.0f} s', flush=True)

    candidates = pd.DataFrame(records)
    candidates.to_csv(os.path.join(OUT, 'candidates_local.csv'), index=False)
    order = [db.chain_id[q] for q in QUERIES]
    top1 = candidates[candidates['rank'] == 1].pivot(index='query_id', columns='method', values='tm_score').loc[order]
    best5 = candidates.groupby(['query_id', 'method']).tm_score.max().unstack().loc[order]
    first = candidates[candidates['rank'] == 1]
    summary = pd.DataFrame({
        'Queries': top1.notna().sum(),
        'Queries with a template': first.groupby('method').template_id.apply(lambda s: s.notna().sum()),
        'Mean TM, first-ranked': top1.mean(),
        'Median TM, first-ranked': top1.median(),
        'Mean TM, best of 5 (oracle)': best5.mean(),
        'Share TM >= 0.45, first-ranked': (top1 >= 0.45).mean(),
        'Share TM >= 0.45, best of 5 (oracle)': (best5 >= 0.45).mean(),
        'Mean identity, first-ranked': first[first.template_id.notna()].groupby('method').identity.mean(),
    }).loc[methods].round(3)
    summary.to_csv(os.path.join(OUT, 'summary_local.csv'))
    print(summary.T.to_string())

    lines = []
    if args.hits:
        rfam, fallback, sequence, random_ = methods
        found = candidates[candidates.method == rfam].groupby('query_id').template_id.apply(
            lambda s: s.notna().any()).loc[order].values
        for label, table in (('first-ranked', top1), ('best-of-5 oracle', best5)):
            lines.append(compare(table[fallback].values, table[sequence].values,
                                 f'{label}, Rfam with fallback - sequence alignment, all queries', rng))
            lines.append(compare(table[fallback].values, table[random_].values,
                                 f'{label}, Rfam with fallback - random, all queries', rng))
            lines.append(compare(table[rfam].values[found], table[sequence].values[found],
                                 f'{label}, Rfam - sequence alignment, only queries with an Rfam template', rng))
    else:
        for label, table in (('first-ranked', top1), ('best-of-5 oracle', best5)):
            lines.append(compare(table['Sequence alignment'].values, table['Random'].values,
                                 f'{label}, sequence alignment - random, all queries', rng))
    print('\n'.join(lines))
    with open(os.path.join(OUT, 'statistics_local.txt'), 'w') as handle:
        handle.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
