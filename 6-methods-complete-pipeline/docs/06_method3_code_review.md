# Method 3 code review (language-model embeddings)

Notebook: `method3_final.ipynb`.

**The idea:** RibonanzaNet2, a pretrained RNA language model, turns each RNA into one vector of 384 numbers. Templates are the library RNAs whose vectors point in the most similar direction (cosine similarity). Their coordinates are copied exactly as in Method 1.

**Overall verdict: the code runs correctly and the numbers it reports are right. Two things in it are worth fixing** (see "Problems found").

## Step by step

| Step | What it does | How I checked it | Verdict |
|---|---|---|---|
| 1. Setup | Downloads RNAPro's code at a fixed version and builds US-align | Read the code | ✅ OK |
| 2. Model download | Gets the RibonanzaNet2 weights (387 MB) from Kaggle | Read the code. The output shows the right file sizes | ✅ OK |
| 3. Load model | Loads the weights with `strict=True`, `eval()` mode, mean-pool + L2-normalise | Read the code. The notebook prints 384 numbers per RNA, length 1.0, and the same result twice | ✅ OK, but see note 3 |
| 4. Embeddings | Embeds all 1,884 chains | Not re-run: needs a GPU and the 387 MB model | ⚠️ Taken from Colab |
| 5. Data | Same data loading as Method 1 | Same counts as Method 1 | ✅ Same |
| 6. Cosine search + leakage filter | Dot product of unit vectors, same leakage filter | Tests on made-up vectors: leaks never returned, results sorted by similarity | ✅ Correct |
| 7. Alignment and TM-score | Identical to Method 1 | Already verified (5 example scores match exactly) | ✅ Correct |
| 8–9. Baselines | Sequence alignment and random | Re-run here: **all 16 baseline numbers match** (mean, median, best of 5, share ≥ 0.45, coverage, identity) | ✅ Same |
| 9b. Re-normalising the embeddings | Tries 6 variants, picks one on the **validation** set, runs it once on test | Tests: statistics come from the library only, so no test leakage. Vectors stay unit length. "centred-topK" really removes the top K directions | ✅ Correct and fair |
| 10. Family check | Do nearest neighbours share a family? Embeddings vs 4-letter words vs chance | Re-ran the 4-mer and chance parts: **1,265 chains, 0.949 / 0.978, 0.003 / 0.017. All match** | ✅ Same |
| 12. RNAPro file | Writes top-5 templates per query | Read the code | ⚠️ Uses the weaker variant (problem 1) |
| 13. New sequence search | Embeds a new RNA and searches | Read the code | ✅ OK |

## Problems found

1. **The RNAPro file uses the weaker embedding.** Step 9b shows the *standardised* embedding is clearly better (0.212 vs 0.133), and it was chosen fairly on the validation set. But Step 12 (the RNAPro templates) and the t-SNE chart still use the *plain* embedding. **Fix:** set `V = adjusted(chosen)` before Steps 11 and 12.
2. **The plain vectors are almost all the same.** Two unrelated RNAs get cosine 0.987, and the top 5 for the example query all get 0.9995. Averaging over every nucleotide leaves one strong shared direction, so the ranking is close to noise. This is why plain embeddings barely beat random (0.133 vs 0.098). Standardising removes that shared direction, which is why it helps. This is a known problem with mean-pooled language-model vectors, and the report should say so.
3. **The model's forward pass is written out by hand.** Step 3 repeats the model's internal steps (encoder → outer product → 48 layers) instead of calling the model's own `forward()`. The notebook comment says it is the same. I could not check this without downloading RNAPro's code. Worth one line in the notebook that compares the two on a short RNA.
4. **The variant is chosen with "best of 5".** That score uses the true structure to pick among 5, so it is an oracle-style number. Choosing with the first-ranked score (the deployable one) would be more consistent. This is minor; it is still done only on validation.
5. **Long RNAs.** RibonanzaNet2 was trained mostly on short RNAs. Embeddings of very long chains (rRNA, up to about 3,000 nucleotides) may be less meaningful. Mention it as a limitation.

## Fair-play checks that passed

- The library is train only, the queries are test only, and no team family is in both.
- Standardisation statistics (mean and spread) come from the **library only**. A test confirms that changing a test RNA's vector changes no other vector.
- The variant was chosen on the **validation** set (122 RNAs), never on test.
