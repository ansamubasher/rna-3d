# RNA template retrieval: method checks

This folder checks the team's template-retrieval methods, re-runs what can be re-run on a Windows laptop, tests the code, and compares every method against three reference points.

## Short answer

| | Method 1: Rfam + Infernal | Method 3: RibonanzaNet2 embeddings | Method 4: secondary structure (ViennaRNA) |
|---|---|---|---|
| Code correct? | ✅ Yes | ✅ Yes, with 2 things to fix (RNAPro file uses the weaker variant; plain vectors nearly identical) | ✅ Yes (structure score is coarse by design) |
| Numbers reproduce? | ✅ Everything re-runnable matches | ✅ Everything re-runnable matches | ✅ **Fully re-run, everything matches** |
| Not re-run here | cmscan scan (Linux only) | embeddings (needs a GPU and the 387 MB model) | nothing |
| Mean TM, #1 template | **0.298** (with fallback) | 0.212 (standardised) | 0.295 (structure + sequence) |
| Better than sequence alignment? | No, the same (p = 0.16) | No, worse (p < 0.001) | No, the same (p = 0.15) |

**Reference points** (same 166 test RNAs): Random 0.098 · MMseqs2 0.117 · Sequence alignment 0.297 · **Oracle 0.403**.

**180 tests pass.** Nothing has been committed to git.

## Read in this order

1. [docs/01_method1_overview.md](docs/01_method1_overview.md): what Method 1 does, in plain words
2. [docs/02_code_review.md](docs/02_code_review.md): Method 1, every step checked
3. [docs/03_tests.md](docs/03_tests.md): what the tests check and how to run them
4. [docs/04_results.md](docs/04_results.md): Method 1 results
5. [docs/05_how_to_rerun.md](docs/05_how_to_rerun.md): how to re-run everything
6. [docs/06_method3_code_review.md](docs/06_method3_code_review.md): Method 3, every step checked
7. [docs/07_method3_results.md](docs/07_method3_results.md): Method 3 results
8. [docs/08_reference_points.md](docs/08_reference_points.md): **Random, MMseqs2 and Oracle, and all methods on one scale**
9. [docs/09_method4_code_review.md](docs/09_method4_code_review.md): Method 4, every step checked
10. [docs/10_method4_results.md](docs/10_method4_results.md): Method 4 results

## Folder layout

```
README.md               this page
docs/                   the documentation
method1/                Method 1 code (testable copy), TM-score copy, statistics, re-run, report
method3/                Method 3 code (testable copy) and re-run
method4/                Method 4 code (testable copy) and full re-run
baselines/              the three reference points: oracle.py, mmseqs2.py, compare.py
tests/                  the tests (pytest)
results/method1/        Method 1 re-run results and charts
results/method3/        Method 3 re-run results
results/method4/        Method 4 re-run results (folds, candidates, statistics)
results/baselines/      Oracle, MMseqs2 and the full comparison + chart
data/data_splits/       the team dataset (from alizeh.zip), not for git
tools/mmseqs/           MMseqs2 for Windows (release 18-8cc5c), not for git
```
