# Method 4 results (secondary structure, ViennaRNA)

## In one sentence

**Predicted 2D folds do carry real information (much better than random), but they add nothing on top of sequence alignment: the best mix (25% structure, 75% sequence) scores the same as sequence alone.**

**This method was fully re-run here**, including the folding with the same ViennaRNA version (2.8.0). Every number matches the Colab notebook.

## Choosing the weight (validation set, 122 RNAs)

| Structure weight | 0 (sequence only) | **0.25** | 0.5 | 0.75 | 1 (structure only) |
|---|---|---|---|---|---|
| Mean TM, #1 template | 0.270 | **0.274** | 0.255 | 0.226 | 0.204 |

The more weight on structure, the worse it gets. 0.25 wins on validation, but only by 0.004.

## Main table (166 test RNAs)

| Method | Mean TM, #1 | Median, #1 | Mean TM, best of 5 | Same fold (≥ 0.45), #1 |
|---|---|---|---|---|
| Structure only | 0.217 | 0.115 | 0.275 | 15.7% |
| **Structure + sequence (0.25)** | **0.295** | 0.152 | 0.332 | 25.9% |
| Sequence alignment | 0.297 | 0.162 | 0.331 | 26.5% |
| Random | 0.098 | 0.092 | 0.148 | 0.0% |

## Are the differences real?

| Comparison (#1 template) | Mean difference | 95% CI | p-value | Better / worse / tied |
|---|---|---|---|---|
| Structure + sequence vs sequence | −0.003 | −0.011 to +0.007 | 0.145 | 36 / 43 / 87 |
| Structure only vs sequence | −0.080 | −0.104 to −0.059 | < 0.001 | 47 / 107 / 12 |
| Structure only vs random | +0.119 | +0.086 to +0.154 | < 0.001 | 120 / 46 / 0 |
| Structure + sequence vs random | +0.197 | +0.158 to +0.237 | < 0.001 | 135 / 31 / 0 |

- **Structure + sequence and sequence alignment are the same**: the CI includes 0.
- **Structure only is clearly worse** than sequence, but clearly better than random.
- New same-fold templates that sequence alignment missed: only **2** (structure only) and **1** (structure + sequence) of 166.

## Why structure does not help here

1. **The structure score is coarse.** It compares only the symbols `(`, `)` and `.`, not which bases pair together. Many unrelated RNAs (for example, any hairpin) look alike.
2. **The folds are predicted, not measured.** ViennaRNA's single best guess can be wrong, especially for long RNAs.
3. **Where the library has a good template, sequence already finds it.** The RNAs without a good sequence match mostly have no good template at all (see the Oracle in [08_reference_points.md](08_reference_points.md)).

## What was verified here

| What | Result |
|---|---|
| ViennaRNA test fold and the 1A9N_Q example fold | ✅ Same |
| All 1,884 folds, average paired share 0.60 | ✅ Same |
| 5 validation weight scores and the chosen weight (0.25) | ✅ Same |
| All 28 numbers in the main table | ✅ Same |
| All CIs and p-values, and better / worse / tied counts | ✅ Same (when TM-scores are rounded to 4 decimals like US-align prints them) |

> **About rounding:** US-align prints TM-scores with 4 decimals. My Python copy keeps full precision. With full precision, 3 "tied" RNAs become tiny wins or losses (for example 48/107/11 instead of 47/107/12). With 4-decimal rounding the counts and p-values match the notebook exactly. Means and CIs match either way.

Files: `results/method4/` (folds, candidates, summary, statistics, weight choice).
