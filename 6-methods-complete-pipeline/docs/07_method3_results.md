# Method 3 results (language-model embeddings)

## In one sentence

**RibonanzaNet2 embeddings do find useful templates (much better than random), but they are clearly worse than plain sequence alignment, and even a simple count of 4-letter words does as well as them.**

## Main table (166 test RNAs)

| Method | Mean TM, #1 template | Median, #1 | Mean TM, best of 5 | Same fold (≥ 0.45), #1 |
|---|---|---|---|---|
| Embedding, plain | 0.133 | 0.106 | 0.209 | 4.2% |
| **Embedding, standardised** (chosen on validation) | **0.212** | 0.121 | 0.272 | 13.9% |
| 4-mer word counts (extra check, no language model) | 0.220 | 0.120 | 0.260 | 16.9% |
| Sequence alignment | 0.297 | 0.162 | 0.331 | 26.5% |
| Random | 0.098 | 0.092 | 0.148 | 0.0% |

## Are the differences real?

| Comparison (#1 template) | Mean difference | 95% CI | p-value | Better / worse / tied |
|---|---|---|---|---|
| Plain embedding vs sequence | −0.164 | −0.203 to −0.127 | < 0.001 | 42 / 123 / 1 |
| Standardised vs sequence | −0.086 | −0.113 to −0.060 | < 0.001 | 56 / 103 / 7 |
| Standardised vs random | +0.114 | +0.081 to +0.148 | < 0.001 | 121 / 45 / 0 |
| 4-mer vs sequence (re-run here) | −0.077 | −0.109 to −0.049 | < 0.001 | 67 / 84 / 15 |

- Sequence alignment is **significantly better** than both embedding versions.
- Embeddings are **significantly better than random**, so they do carry real information.
- Standardising the vectors helps a lot: 0.133 → 0.212.
- The embedding found a same-fold template that sequence alignment missed for only **1** of 166 RNAs.

## Does the embedding know RNA families?

For each chain: is its nearest neighbour (from another PDB entry) in the same team family?

| Vectors | Top 1 | Top 5 |
|---|---|---|
| Chance | 0.3% | 1.7% |
| Embedding, plain | 50.6% | 60.2% |
| Embedding, standardised | 73.6% | n/a |
| **4-mer word counts** | **94.9%** | **97.8%** |

The embedding is far above chance, but **simple 4-letter word counts recognise families much better**. The language model adds no family information that sequence letters alone do not already give.

## Why this matters for the project

Language-model embedding similarity, in this form (averaging the final layer), is **not a better template finder than sequence search** on this data. If the team keeps this method, the useful next step is to compare per-nucleotide embeddings (as RNAPro-EBA does) instead of one averaged vector.

## What was verified here

| What | Result |
|---|---|
| Sequence and random baselines: all 16 numbers | ✅ Same as notebook |
| 4-mer family check: chains tested, hit rates, chance | ✅ Same as notebook |
| Cosine search, leakage filter, standardisation logic | ✅ Tests pass |
| No test leakage in standardisation | ✅ Test passes |
| The embedding rows (0.133, 0.212, family 50.6% / 73.6%) | ⚠️ Taken from the Colab run. The embeddings file was not available here |

To re-check the embedding rows too, put `ribonanzanet2_mean_l2.npz` (inside `method3_results.zip`) in this folder and run:

```bash
python -m method3.reproduce --embeddings ribonanzanet2_mean_l2.npz
```
