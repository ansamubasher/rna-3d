# Tests

## How to run

```bash
python -m pytest -q -p no:cacheprovider tests
```

You need Python with `numpy`, `pandas` and `pytest`. The tests that use the real data need the dataset in `data/data_splits/`. If it is missing, those tests are skipped, not failed.

**Result: 180 passed, 0 failed** (about 20 seconds).

## What is tested

| File | What it checks | Number of tests |
|---|---|---|
| `tests/test_alignment.py` | Alignment gives the best possible score: checked against a slow textbook version on 40 random pairs. The traceback is optimal on 40 more pairs. End gaps are free. Coordinates are copied to the right positions. Identity and coverage are right | 85 |
| `tests/test_retrieval.py` | The leakage filter removes the query itself, the same PDB entry and the same team family. Rfam retrieval returns only allowed, same-family chains in score order. Fallback fills to 5 with no duplicates. A query with no family gives exactly the sequence-search result. The cmscan table is read with the right columns, and `=` and `-` hits are dropped | 6 |
| `tests/test_scoring.py` | TM-score is 1.0 for the same shape after any rotation. Missing model atoms lower the score, and missing true atoms are ignored. **The 5 TM-scores printed in the notebook are reproduced exactly.** The PDB writer round-trips. Gap filling leaves no blanks. The Wilcoxon p-value equals a brute-force count | 27 |
| `tests/test_data.py` | Real data: 1,884 chains, the right split sizes, 166 queries, no team family shared between train and test, sequences match coordinates | 4 |
| `tests/test_method3.py` | Method 3: cosine search ranks correctly and never returns leaks. All 6 embedding variants stay unit length. "centred-topK" removes the top K directions. Standardisation uses library statistics only (no test leakage). 4-mer vectors and the family check count correctly. The embeddings file is read in the right order | 16 |
| `tests/test_method4.py` | Method 4: the dot-bracket alignment equals a slow textbook version on 30 random cases. The same fold scores perfectly. Weight 0 ranks exactly like sequence and weight 1 exactly like structure. The weight choice and tie rule are right. ViennaRNA reproduces the notebook's two example folds | 37 |
| `tests/test_baselines.py` | MMseqs2 hits pass the leakage filter, are ranked by bit score and are counted once. **No method ever beats the Oracle.** Every Oracle template passes the leakage filter | 5 |

## Where the code under test lives

The notebook's functions were copied into `method1/pipeline.py`, with the same logic. They now take their inputs as arguments, so they can be tested. Two helpers are new:

- `method1/tmscore.py` is a Python copy of US-align's TM-score (`-TMscore 1`, RNA settings), so scores can be checked without installing US-align.
- `method1/stats.py` holds the bootstrap CI and the Wilcoxon test, without scipy.
