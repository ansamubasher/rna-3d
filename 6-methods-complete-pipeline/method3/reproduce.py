"""Re-run Method 3 (method3_final.ipynb) on this computer.

Usage:
    python -m method3.reproduce                                   # parts that need no embeddings
    python -m method3.reproduce --embeddings ribonanzanet2_mean_l2.npz   # everything

Without the embeddings file this still checks: the baselines (Step 9), the 4-mer family check (Step 10),
and an extra "4-mer retrieval" check (is the language model better than plain 4-letter-word counts?).
The embeddings come from RibonanzaNet2 on a GPU, so they are taken from the notebook's saved file.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from method1 import pipeline as P
from method1.stats import compare
from method1.tmscore import tm_score
from method3 import pipeline as M

ROOT = os.path.join(os.path.dirname(__file__), '..')
OUT = os.path.join(ROOT, 'results', 'method3')
KS = 5


def score_templates(db, SEQ, COORDS, qid, template_indices):
    out = []
    for rank, ti in enumerate(template_indices, 1):
        tid = db.chain_id[ti]
        xyz, identity, coverage = P.transfer_coordinates(SEQ[qid], SEQ[tid], COORDS[tid])
        out.append({'rank': rank, 'template_id': tid, 'identity': identity, 'coverage': coverage,
                    'tm_score': tm_score(xyz, COORDS[qid])})
    return out


def run_vectors(X, name, db, SEQ, COORDS, LIB, queries):
    """Top-5 cosine retrieval with vectors X for every query, scored."""
    rows = []
    for qi in queries:
        qid = db.chain_id[qi]
        picked = [i for i, _ in M.retrieve_by_embedding(X, db, LIB, X[qi], qi, KS)]
        for r in score_templates(db, SEQ, COORDS, qid, picked):
            rows.append({'query_id': qid, 'method': name, 'cosine': float(X[qi] @ X[db.index[db.chain_id == r['template_id']][0]]), **r})
    return pd.DataFrame(rows)


def summarise(candidates, methods):
    top1 = candidates[candidates['rank'] == 1].pivot(index='query_id', columns='method', values='tm_score')
    best5 = candidates.groupby(['query_id', 'method']).tm_score.max().unstack()
    first = candidates[candidates['rank'] == 1]
    summary = pd.DataFrame({
        'Mean TM, top 1': top1.mean(), 'Median TM, top 1': top1.median(),
        'Mean TM, best of 5': best5.mean(), 'Median TM, best of 5': best5.median(),
        'Share TM >= 0.45, top 1': (top1 >= 0.45).mean(), 'Share TM >= 0.45, best of 5': (best5 >= 0.45).mean(),
        'Mean coverage, top 1': first.groupby('method').coverage.mean(),
        'Mean identity, top 1': first.groupby('method').identity.mean(),
    }).loc[methods].round(3)
    return summary, top1, best5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--embeddings', help='ribonanzanet2_mean_l2.npz from the notebook')
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    db, SEQ, COORDS, LIB, QUERIES = P.load_data(P.DATA_DIR)
    rng = np.random.default_rng(42)
    lines, started = [], time.time()

    # Baselines: identical code and seed to Method 1, so reuse that re-run
    base = pd.read_csv(os.path.join(ROOT, 'results', 'method1', 'candidates_local.csv'))
    base = base[base.method.isin(['Sequence alignment', 'Random'])]

    # Step 10: family check with 4-mers (needs no embeddings)
    K = M.kmer_vectors(list(db.sequence))
    kmer_hits, chance, tested = M.family_check(K, db.pdb_id.values, db.family.values)
    family = {'Chains tested': tested, '4-mer hit rate, top 1': kmer_hits[1], '4-mer hit rate, top 5': kmer_hits[5],
              'Chance, top 1': chance[1], 'Chance, top 5': chance[5]}

    # Extra check: retrieve with 4-mer vectors instead of the language model
    kmer = run_vectors(K, '4-mer composition (extra check)', db, SEQ, COORDS, LIB, QUERIES)
    print(f'4-mer retrieval scored, {time.time() - started:.0f} s', flush=True)
    parts = [base, kmer]
    methods = ['Sequence alignment', 'Random', '4-mer composition (extra check)']

    if args.embeddings:
        V = M.load_embeddings(args.embeddings, list(db.chain_id))
        plain = run_vectors(V, 'Embedding (RibonanzaNet2)', db, SEQ, COORDS, LIB, QUERIES)
        emb_hits, _, _ = M.family_check(V, db.pdb_id.values, db.family.values)
        family.update({'Embedding hit rate, top 1': emb_hits[1], 'Embedding hit rate, top 5': emb_hits[5]})
        # Step 9b: choose the re-normalisation on the validation split, then run it once on test
        validation = np.where((db.split.values == 'val') & (~db.borderline.values.astype(bool)))[0]
        choice = []
        for name in M.VARIANTS:
            val = run_vectors(M.adjusted(V, LIB, name), name, db, SEQ, COORDS, LIB, validation)
            choice.append((name, val.groupby('query_id').tm_score.max().mean()))
            print(f'validation {name}: best-of-5 mean {choice[-1][1]:.3f}', flush=True)
        chosen = max(choice, key=lambda c: c[1])[0]
        pd.DataFrame(choice, columns=['variant', 'validation_best5_mean_tm']).round(4).to_csv(
            os.path.join(OUT, 'validation_choice.csv'), index=False)
        tuned = run_vectors(M.adjusted(V, LIB, chosen), f'Embedding, {chosen}', db, SEQ, COORDS, LIB, QUERIES)
        parts = [plain, tuned] + parts
        methods = ['Embedding (RibonanzaNet2)', f'Embedding, {chosen}'] + methods
        lines.append(f'Chosen on validation: {chosen}')

    candidates = pd.concat(parts, ignore_index=True)
    candidates.to_csv(os.path.join(OUT, 'candidates_local.csv'), index=False)
    summary, top1, best5 = summarise(candidates, methods)
    summary.to_csv(os.path.join(OUT, 'summary_local.csv'))
    with open(os.path.join(OUT, 'family_check_local.json'), 'w') as handle:
        json.dump({k: round(v, 4) if isinstance(v, float) else v for k, v in family.items()}, handle, indent=1)

    for method in methods:
        if method == 'Sequence alignment':
            continue
        for label, table in (('top 1', top1), ('best of 5', best5)):
            lines.append(compare(table[method].values, table['Sequence alignment'].values,
                                 f'{label}, {method} - Sequence alignment', rng))
    with open(os.path.join(OUT, 'statistics_local.txt'), 'w') as handle:
        handle.write('\n'.join(lines) + '\n')
    print(summary.T.to_string())
    print(json.dumps(family, indent=1))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
