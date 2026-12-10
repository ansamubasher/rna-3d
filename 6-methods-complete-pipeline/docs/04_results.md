# Method 1 results

## In one sentence

**Rfam finds templates for about a third of the test RNAs, and for those it picks almost the same templates as plain sequence alignment, so it gives no measurable improvement in TM-score. It does add a useful family label (such as "tRNA").**

## Main table (166 test RNAs)

TM-score of the copied coordinates against the true structure. 0.45 or more usually means the same overall fold.

| Method | RNAs with a template | Mean TM, #1 template | Mean TM, best of 5 (oracle) | Same fold (≥ 0.45), #1 template |
|---|---|---|---|---|
| Rfam only | 56 | 0.187 | 0.200 | 24.1% |
| **Rfam + fallback** | 166 | **0.298** | **0.333** | **26.5%** |
| Sequence alignment | 166 | 0.297 | 0.331 | 26.5% |
| Random | 166 | 0.098 | 0.148 | 0.0% |

![Mean TM-score per method](../results/method1/chart_mean_tm.svg)

## Are the differences real?

| Comparison (#1 template) | Mean difference | 95% CI | p-value | Better / worse / tied |
|---|---|---|---|---|
| Rfam + fallback vs sequence | +0.001 | −0.001 to +0.003 | 0.16 | 6 / 3 / 157 |
| Rfam + fallback vs random | +0.201 | +0.162 to +0.241 | < 0.001 | 140 / 26 / 0 |
| Rfam vs sequence, only the 56 RNAs Rfam covers | +0.003 | −0.001 to +0.009 | 0.16 | 6 / 3 / 47 |

- **Rfam + fallback and sequence alignment are the same** in practice. They tie on 157 of 166 RNAs.
- **Both are much better than random.**
- Rfam found **no** same-fold template that sequence alignment missed (0 of 166).
- For the 56 RNAs that Rfam covers, the top 5 templates were identical to sequence alignment's top 5 in 64.3% of cases.

## The scores are "all or nothing"

![Spread of first-ranked TM-scores](../results/method1/chart_tm_spread.svg)

Most RNAs get either a **very good** template (TM 0.8 to 0.9, usually large well-known families like tRNA) or **almost nothing** (TM below 0.2). Few are in between. This is why the mean (0.297) is far above the median (0.162).

## The 56 vs the 110

| Group | Rfam | Sequence | Random | Same fold (both methods) |
|---|---|---|---|---|
| 56 RNAs with an Rfam template | 0.554 | 0.551 | 0.090 | 71.4% |
| 110 RNAs without an Rfam template | (no template) | 0.168 | n/a | 3.6% (sequence) |

The 110 RNAs without an Rfam template are the **hard cases**. Rfam cannot help them, because they are not in any Rfam family that the library contains. Other methods (embeddings, secondary structure, local motifs) should focus here.

## Rfam labelling

- 855 of 1,884 chains (45.4%) got an Rfam family.
- Most common: tRNA (275), 5S rRNA (92), 5.8S rRNA (37), SAM riboswitch (24).
- Of the 166 test RNAs, 71 got a family, and 56 of those share a family with the library.

## What was verified here (re-run on this laptop)

| What | Result |
|---|---|
| Data counts and splits | ✅ Same as notebook |
| No team family in both train and test | ✅ Confirmed (0 shared) |
| Sequence alignment baseline: all 7 numbers | ✅ Same as notebook |
| Random baseline: all 7 numbers | ✅ Same as notebook |
| 5 example TM-scores (query 1H3E_B) | ✅ Exactly the same |
| RNAPro file size (13,951 rows) | ✅ Equals the total length of the 166 queries |
| 56-RNA and 110-RNA numbers in the report | ✅ Agree with the main table by arithmetic (for example 0.187 × 166 = 0.554 × 56) |
| Rfam labels and the two Rfam rows | ⚠️ Taken from the Colab run. cmscan cannot run on Windows |

Full number-by-number table: [results/method1/verification_table.md](../results/method1/verification_table.md).

## Limitations

1. RNAPro itself was not run. The scores measure copied template coordinates, not final predictions.
2. The Rfam release used was not recorded. Save it for the final report.
3. The 56 RNAs that Rfam covers are mostly big families (tRNA, 5S rRNA), where sequence alignment already works well.
4. The leakage filter uses the team's family labels. A test RNA can still share a broad Rfam family with library chains: for example, tRNA spans many team families.
