# Results

## Data used
- **Dataset:** `rna-structural-tokens` (`data_splits.zip`). It has 1,884 RNA chains in family-aware splits: train 1,549, val 159, test 176. Tokens come from RiboSeek 0.2.0.
- **Token model:** Haleema's transformer (`token_model.zip`, trained in `token_model_training.ipynb`). It reads the RNA sequence and predicts one RS-20 structural token per nucleotide. RS-80 is derived as RS-20 × 4 + base.
- **Template search:** `template_search_val.zip` on val and `template_search_test.tsv` on test. Each query searches the template database while excluding its own chain, related families and later-released structures. Each hit is judged by TM-score against the query's real structure.
- **Borderline chains:** every number is reported twice, with all chains (`all`) and without borderline chains (`no_borderline`). Borderline chains are somewhat similar to training data.

## 1. Token prediction (RS-20)
Baselines are fitted on train only: `majority` always predicts the most common token, `base_only` predicts the most common token for each base, and `window_k7` is a logistic regression on ±7 neighbouring nucleotides.
Full table, including accuracy by chain length: `token_results.tsv`.

| Method | Val acc | Val macro-F1 | **Test acc** | **Test macro-F1** | Test top-3 acc |
|---|---|---|---|---|---|
| majority | 18.3 | 1.5 | 20.9 | 1.7 | – |
| base_only | 20.2 | 2.8 | 21.2 | 2.8 | – |
| window_k7 | 22.0 | 7.1 | 22.8 | 6.7 | – |
| **transformer model** | **27.0** | **16.6** | **29.1** | **20.0** | **57.9** |
| transformer, no borderline | 27.3 | 16.0 | 29.5 | 20.5 | 58.0 |

- On test the model beats the best baseline by +6.3 accuracy points and roughly triples macro-F1 (20.0 vs 6.7). This means it learned some structure beyond the base identity.
- Removing borderline chains doesn't lower its scores, so the gain isn't coming from near-duplicates of training chains.
- Accuracy drops on long chains (201–500 nt): 19.5% on test vs about 31–33% for chains of 51–200 nt.
- RS-80 accuracy equals RS-20 accuracy, because the base part of RS-80 is always correct.
- Val accuracy here is 27.0% vs 27.1% in `metrics.json`. The notebook's own check of the saved predictions also gives 27.0%. The 0.1 difference comes from re-running predictions through `predict.py`, not from a scoring error.

## 2. Template search (test, all 176 chains; 85 have at least one relevant template)
Full tables: `template_search_test.tsv` and `template_search_val.tsv`.

| Method | What it uses | Recall@1 | Recall@5 | Mean top-1 TM |
|---|---|---|---|---|
| mmseqs2 | standard sequence search (**baseline**) | 50.6 | 51.8 | 0.213 |
| sequence_only | sequence alignment only | 76.5 | 82.4 | 0.424 |
| oracle_rs20 | true RS-20 tokens (**upper bound**) | 74.1 | 81.2 | 0.423 |
| oracle_rs80 | true RS-80 tokens (**upper bound**) | 74.1 | 75.3 | 0.419 |
| pred_rs20_top1 | model's predicted RS-20 | 48.2 | 57.6 | 0.347 |
| pred_rs20_top3 | top-3 predicted RS-20 | 50.6 | 68.2 | 0.355 |
| pred_rs80_top1 | model's predicted RS-80 | 54.1 | 63.5 | 0.352 |

- Predicted tokens beat MMseqs2 on recall@5 (up to 68.2 vs 51.8) and on top-1 TM-score (0.35 vs 0.21).
- Predicted tokens are still below sequence-only search and below the oracle tokens.
- On this dataset, true tokens (the oracle) don't beat plain sequence search, so the tokens add little over sequence alone here.

## Limitation
The dataset has no modified bases. Heavily modified RNAs, mostly tRNAs, were dropped, so they are under-represented.

## Reproduce
`python work/score_tokens.py` (needs numpy and scikit-learn). It writes `results/token_results.tsv`.
