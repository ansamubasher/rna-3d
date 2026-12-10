"""MMseqs2 (the paper's baseline): nucleotide sequence search of each test query against the library.

Steps: write the 166 queries and the 1,549 library chains as FASTA, run
    mmseqs easy-search queries.fa library.fa hits.m8 tmp --search-type 3 -s 7.5 -e 10 --max-seqs 2000
keep hits that pass the same leakage filter as every method, rank them by bit score, take the top 5,
copy coordinates and score with TM-score. A query with no allowed hit gets no template (TM-score 0).

Usage:  python -m baselines.mmseqs2 --mmseqs path/to/mmseqs(.bat|.exe)
Output: results/baselines/mmseqs2_hits.m8, mmseqs2_candidates.csv
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from method1 import pipeline as P  # noqa: E402
from method1.tmscore import tm_score  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..')
OUT = os.path.join(ROOT, 'results', 'baselines')
COLUMNS = ['query', 'target', 'fident', 'alnlen', 'evalue', 'bits']
KS = 5


def find_mmseqs(given=None):
    candidates = [given, os.environ.get('MMSEQS'), shutil.which('mmseqs')]
    candidates += glob.glob(os.path.join(ROOT, 'tools', 'mmseqs*', '**', 'mmseqs*'), recursive=True)
    for path in candidates:
        if path and os.path.isfile(path) and os.path.basename(path).split('.')[0] == 'mmseqs':
            return os.path.abspath(path)   # the search runs inside its own work folder
    return None


def read_m8(path):
    return pd.read_csv(path, sep='\t', header=None, names=COLUMNS)


def rank_hits(db, lib, hits, query_index, k=KS):
    """Allowed library hits for one query, best bit score first (ties: lower E-value)."""
    qid = db.chain_id[query_index]
    allowed = set(db.chain_id.values[lib][P.leakage_filter(db, query_index, lib)])
    mine = hits[(hits['query'] == qid) & hits['target'].isin(allowed)]
    mine = mine.sort_values(['bits', 'evalue'], ascending=[False, True]).drop_duplicates('target')
    return list(mine['target'][:k])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mmseqs', help='path to the mmseqs program')
    args = parser.parse_args()
    mmseqs = find_mmseqs(args.mmseqs)
    if mmseqs is None:
        sys.exit('MMseqs2 not found. Put it in tools/ or pass --mmseqs PATH.')
    os.makedirs(OUT, exist_ok=True)

    db, SEQ, COORDS, LIB, QUERIES = P.load_data(P.DATA_DIR)
    work = os.path.join(OUT, 'mmseqs_work')
    os.makedirs(work, exist_ok=True)
    for name, indices in (('queries.fa', QUERIES), ('library.fa', LIB)):
        with open(os.path.join(work, name), 'w') as handle:
            for i in indices:
                handle.write(f'>{db.chain_id[i]}\n{SEQ[db.chain_id[i]]}\n')
    m8 = os.path.join(OUT, 'mmseqs2_hits.m8')
    command = [mmseqs, 'easy-search', 'queries.fa', 'library.fa', os.path.abspath(m8), 'tmp',
               '--search-type', '3', '-s', '7.5', '-e', '10', '--max-seqs', '2000', '--threads', '8',
               '--format-output', ','.join(COLUMNS)]
    print(' '.join(command), flush=True)
    subprocess.run(command, cwd=work, check=True)
    with open(os.path.join(OUT, 'mmseqs2_version.txt'), 'w') as handle:
        handle.write(subprocess.run([mmseqs, 'version'], capture_output=True, text=True).stdout)

    hits = read_m8(m8)
    records = []
    for qi in QUERIES:
        qid = db.chain_id[qi]
        templates = rank_hits(db, LIB, hits, qi)
        if not templates:
            records.append({'query_id': qid, 'method': 'MMseqs2', 'rank': 1, 'template_id': None,
                            'identity': 0.0, 'coverage': 0.0, 'tm_score': 0.0})
        for rank, tid in enumerate(templates, 1):
            xyz, identity, coverage = P.transfer_coordinates(SEQ[qid], SEQ[tid], COORDS[tid])
            records.append({'query_id': qid, 'method': 'MMseqs2', 'rank': rank, 'template_id': tid,
                            'identity': identity, 'coverage': coverage, 'tm_score': tm_score(xyz, COORDS[qid])})
    candidates = pd.DataFrame(records)
    candidates.to_csv(os.path.join(OUT, 'mmseqs2_candidates.csv'), index=False)
    first = candidates[candidates['rank'] == 1]
    print(f'MMseqs2: queries with a template {first.template_id.notna().sum()}/{len(QUERIES)}, '
          f'mean TM first-ranked {first.tm_score.mean():.3f}, share >= 0.45 {np.mean(first.tm_score >= 0.45):.3f}')


if __name__ == '__main__':
    main()
