"""Checks on the real dataset (notebook Step 3). Skipped if the data folder is missing."""
import numpy as np

from conftest import needs_data


@needs_data
def test_counts_match_the_notebook(data):
    db, SEQ, COORDS, LIB, QUERIES = data
    assert len(db) == 1884
    assert db.split.value_counts().to_dict() == {'train': 1549, 'test': 176, 'val': 159}
    assert len(LIB) == 1549 and len(QUERIES) == 166


@needs_data
def test_sequences_and_coordinates_agree(data):
    db, SEQ, COORDS, LIB, QUERIES = data
    assert all(len(SEQ[c]) == len(COORDS[c]) for c in db.chain_id)
    assert set(''.join(SEQ.values())) <= set('ACGU')
    resolved = np.mean([np.isfinite(COORDS[c][:, 0]).mean() for c in db.chain_id])
    assert round(resolved, 3) == 0.976


@needs_data
def test_no_team_family_shared_between_library_and_test(data):
    db, SEQ, COORDS, LIB, QUERIES = data
    assert not set(db.family.values[LIB]) & set(db.family.values[QUERIES])


@needs_data
def test_queries_are_test_and_not_borderline(data):
    db, SEQ, COORDS, LIB, QUERIES = data
    assert (db.split.values[QUERIES] == 'test').all()
    assert not db.borderline.values[QUERIES].any()
    assert (db.split.values[LIB] == 'train').all()
