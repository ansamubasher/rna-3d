import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from method1 import pipeline as P  # noqa: E402

HAS_DATA = os.path.exists(os.path.join(P.DATA_DIR, 'template_db.tsv'))
needs_data = pytest.mark.skipif(not HAS_DATA, reason='dataset not found in data/data_splits')


@pytest.fixture(scope='session')
def data():
    if not HAS_DATA:
        pytest.skip('dataset not found')
    return P.load_data(P.DATA_DIR)
