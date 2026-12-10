"""Reference points: MMseqs2 hit ranking and Oracle sanity checks."""
import os

import numpy as np
import pandas as pd
import pytest

from baselines import mmseqs2
from test_retrieval import ROWS

RESULTS = os.path.join(os.path.dirname(__file__), '..', 'results')


@pytest.fixture
def toy_db():
    db = pd.DataFrame(ROWS, columns=['chain_id', 'pdb_id', 'family', 'split', 'release_date'])
    return db, np.where(db.split.values == 'train')[0]


def test_mmseqs_hits_use_leakage_filter_and_bit_score(toy_db, tmp_path):
    db, lib = toy_db
    m8 = tmp_path / 'hits.m8'
    m8.write_text('\n'.join([
        'Q1_A\tQ1_B\t1.0\t50\t1e-30\t99',    # same PDB entry -> removed
        'Q1_A\tF1_A\t1.0\t50\t1e-30\t98',    # same team family -> removed
        'Q1_A\tT3_A\t0.8\t50\t1e-10\t40',
        'Q1_A\tT1_A\t0.9\t50\t1e-12\t60',
        'Q1_A\tT1_A\t0.5\t20\t1e-02\t10',    # second hit to the same chain -> counted once
        'Q1_A\tT5_A\t0.7\t50\t1e-10\t40',
        'OTHER\tT6_A\t0.9\t50\t1e-30\t90',   # another query
    ]) + '\n')
    hits = mmseqs2.read_m8(m8)
    assert list(hits.columns) == mmseqs2.COLUMNS
    assert mmseqs2.rank_hits(db, lib, hits, 0) == ['T1_A', 'T3_A', 'T5_A']
    assert mmseqs2.rank_hits(db, lib, hits, 0, k=1) == ['T1_A']


def test_mmseqs_no_hits_gives_empty_list(toy_db):
    db, lib = toy_db
    empty = pd.DataFrame(columns=mmseqs2.COLUMNS)
    assert mmseqs2.rank_hits(db, lib, empty, 0) == []


def test_find_mmseqs_rejects_missing_path():
    found = mmseqs2.find_mmseqs('does/not/exist/mmseqs')
    assert found is None or os.path.isfile(found)        # never returns a path that is not there


ORACLE = os.path.join(RESULTS, 'baselines', 'oracle_best.csv')
needs_oracle = pytest.mark.skipif(not os.path.exists(ORACLE), reason='run python -m baselines.oracle first')


@needs_oracle
def test_oracle_is_never_beaten():
    """No method's #1 template can score above the best of all eligible templates."""
    oracle = pd.read_csv(ORACLE).set_index('query_id').tm_score
    local = pd.read_csv(os.path.join(RESULTS, 'method1', 'candidates_local.csv'))
    for method, group in local.groupby('method'):
        best = group.groupby('query_id').tm_score.max()
        assert (best <= oracle.loc[best.index] + 1e-3).all(), method
    assert len(oracle) == 166


@needs_oracle
def test_oracle_templates_pass_leakage_filter():
    from method1 import pipeline as P
    db = pd.read_csv(os.path.join(P.DATA_DIR, 'template_db.tsv'), sep='\t', keep_default_na=False).set_index('chain_id')
    best = pd.read_csv(ORACLE)
    q, t = db.loc[best.query_id], db.loc[best.template_id]
    assert (t.split.values == 'train').all()
    assert (q.pdb_id.values != t.pdb_id.values).all()
    assert (q.family.values != t.family.values).all()
