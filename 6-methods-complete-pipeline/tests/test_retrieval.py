"""Leakage filter, cmscan table reading and Rfam retrieval (notebook Steps 4, 7, 8) on made-up data."""
import numpy as np
import pandas as pd
import pytest

from method1 import pipeline as P

# chain_id, pdb_id, family, split, release_date
ROWS = [
    ('Q1_A', 'q1', 1, 'test', '2020-01-01'),
    ('Q1_B', 'q1', 9, 'train', '2019-01-01'),   # same PDB entry as the query -> must be removed
    ('F1_A', 'f1', 1, 'train', '2019-01-01'),   # same team family -> must be removed
    ('T1_A', 't1', 2, 'train', '2019-01-01'),
    ('T2_A', 't2', 3, 'train', '2021-01-01'),   # released after the query
    ('T3_A', 't3', 4, 'train', '2019-01-01'),
    ('T4_A', 't4', 5, 'train', '2019-01-01'),
    ('T5_A', 't5', 6, 'train', '2019-01-01'),
    ('T6_A', 't6', 7, 'train', '2019-01-01'),
]


@pytest.fixture
def toy():
    db = pd.DataFrame(ROWS, columns=['chain_id', 'pdb_id', 'family', 'split', 'release_date'])
    lib = np.where(db.split.values == 'train')[0]
    # sequence scores of query Q1_A against each library chain (higher = more similar)
    score_row = np.array([100, 90, 50, 40, 30, 20, 10, 5], dtype=float)
    rfam_of = {'Q1_A': {'RF00005'}, 'Q1_B': {'RF00005'}, 'F1_A': {'RF00005'},
               'T1_A': {'RF00001'}, 'T2_A': {'RF00005'}, 'T4_A': {'RF00005', 'RF00162'}}
    return db, lib, score_row, rfam_of


def test_leakage_filter_removes_self_pdb_and_family(toy):
    db, lib, _, _ = toy
    allowed = P.leakage_filter(db, 0, lib)
    assert dict(zip(db.chain_id[lib], allowed)) == {
        'Q1_B': False, 'F1_A': False, 'T1_A': True, 'T2_A': True, 'T3_A': True, 'T4_A': True,
        'T5_A': True, 'T6_A': True}
    assert P.leakage_filter(db, 0, np.array([0]))[0] == False   # noqa: E712 - the query itself


def test_leakage_filter_new_sequence_and_date(toy):
    db, lib, _, _ = toy
    assert P.leakage_filter(db, None, lib).all()
    dated = P.leakage_filter(db, 0, lib, use_date_cutoff=True)
    assert not dated[list(db.chain_id[lib]).index('T2_A')]


def test_rfam_only_returns_allowed_same_family_ranked_by_score(toy):
    db, lib, score_row, rfam_of = toy
    chosen = [db.chain_id[i] for i in P.retrieve_rfam(db, lib, score_row, 0, rfam_of, k=5)]
    assert chosen == ['T2_A', 'T4_A']       # Q1_B and F1_A share RF00005 but are leaks


def test_fallback_fills_with_sequence_search_without_duplicates(toy):
    db, lib, score_row, rfam_of = toy
    chosen = [db.chain_id[i] for i in P.retrieve_rfam(db, lib, score_row, 0, rfam_of, k=5, fallback=True)]
    assert chosen == ['T2_A', 'T4_A', 'T1_A', 'T3_A', 'T5_A']
    assert len(set(chosen)) == 5 and not {'Q1_B', 'F1_A'} & set(chosen)


def test_query_without_family(toy):
    db, lib, score_row, rfam_of = toy
    rfam_of = {k: v for k, v in rfam_of.items() if k != 'Q1_A'}
    assert P.retrieve_rfam(db, lib, score_row, 0, rfam_of) == []
    fb = P.retrieve_rfam(db, lib, score_row, 0, rfam_of, fallback=True)
    seq = P.rank_by_sequence(score_row, lib, P.leakage_filter(db, 0, lib), 5)
    assert fb == seq                         # no family -> fallback is exactly sequence search


TBLOUT = """\
#idx target name          accession query name           accession clan name mdl mdl from   mdl to seq from   seq to strand trunc pass   gc  bias  score   E-value inc olp anyidx afrct1 afrct2 winidx wfrct1 wfrct2 description of target
#--- -------------------- --------- -------------------- --------- --------- --- -------- -------- -------- -------- ------ ----- ---- ---- ----- ------ --------- --- --- ------ ------ ------ ------ ------ ------ ---------------------
1    tRNA                 RF00005   1H3E_B               -         CL00001    cm        1       71        1       74      +    no    1 0.59   0.0   64.1   3.2e-15  !   ^       -      -      -      -      -      - tRNA
2    tRNA-Sec             RF01852   1H3E_B               -         CL00001    cm        1       90        1       74      +    no    1 0.59   0.0   30.2   1.1e-05  !   =       1  1.000  0.990      "      "      " Selenocysteine tRNA
3    5S_rRNA              RF00001   4V8F_A               -         -          cm        1      119      120        1      -    no    1 0.55   0.0   80.0   1.0e-20  !   *       -      -      -      -      -      - 5S ribosomal RNA
4    5S_rRNA              RF00001   4V8F_B               -         -          cm        1      119        1      120      +    no    1 0.55   0.0   80.0   1.0e-20  !   *       -      -      -      -      -      - 5S ribosomal RNA
"""


def test_read_and_filter_tblout(tmp_path):
    path = tmp_path / 'x.tblout'
    path.write_text(TBLOUT)
    raw = pd.DataFrame(P.read_tblout(path))
    assert len(raw) == 4
    first = raw.iloc[0]
    assert (first.chain_id, first.rfam_id, first.rfam_name, first.clan) == ('1H3E_B', 'RF00005', 'tRNA', 'CL00001')
    assert (first.seq_from, first.seq_to, first.strand, first.olp) == (1, 74, '+', '^')
    assert first.score == 64.1 and first.evalue == 3.2e-15
    kept = P.filter_hits(raw)
    assert list(kept.rfam_id) == ['RF00005', 'RF00001']   # '=' overlap and '-' strand dropped
    assert P.families_by_chain(kept) == {'1H3E_B': {'RF00005'}, '4V8F_B': {'RF00001'}}
