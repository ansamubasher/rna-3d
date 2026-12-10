# Method 4 code review (secondary structure, ViennaRNA)

Notebook: `Copy_of_method4_secondary_structure.ipynb`.

**The idea:** ViennaRNA predicts each RNA's 2D fold as a dot-bracket string (`(` and `)` are paired bases, `.` are unpaired). Templates are library RNAs whose fold string lines up well with the query's, optionally mixed with the sequence score. Their coordinates are copied exactly as in Methods 1 and 3.

**Overall verdict: the code is correct.** No bug changes the results. There are two limits of the *method* (not the code), listed below.

## Step by step

| Step | What it does | How I checked it | Verdict |
|---|---|---|---|
| 1. Setup | Installs ViennaRNA and builds US-align | Installed the **same ViennaRNA version (2.8.0)** here. The notebook's test fold `((((...))))`, −4.5 kcal/mol, is reproduced | ✅ OK |
| 2–4. Data, filter, alignment, TM-score, sequence baseline | Identical to Methods 1 and 3 | Already verified | ✅ Same |
| 5. Fold every RNA | Lowest-energy (MFE) fold of all 1,884 chains | Re-run here. The example 1A9N_Q gives the same fold. Test added | ✅ Same |
| 6. Structure score | Lines up the two dot-bracket strings with the same alignment as the sequence baseline | Compared with a slow textbook version on 30 random cases: same score every time. The same fold scores perfectly even inside a longer string | ✅ Correct |
| 7. Choose the weight | `weight × structure + (1 − weight) × sequence`, tries 0 / 0.25 / 0.5 / 0.75 / 1 **on validation only**, using the first-ranked score | Tests: weight 0 = pure sequence ranking, weight 1 = pure structure ranking, ties go to the larger weight | ✅ Correct and fair |
| 8. Results | 4 methods, same statistics as before | Re-run here (see results page) | ✅ See results |
| 10. RNAPro file | Uses the chosen (combined) version | Read the code. Uses the right variant (unlike Method 3) | ✅ OK |
| 11. New sequence search | Folds a new RNA and searches | Read the code | ✅ OK |

## Good choices worth keeping

- The weight is chosen on the **validation** set with the **first-ranked** score, which is the deployable number. That is the right way to do it. (Method 3 used "best of 5".)
- The RNAPro file uses the version chosen on validation.
- Folding and score matrices are saved, so re-runs are fast.

## Limits of the method (not code bugs)

1. **The structure score does not check which bases pair together.** It only lines up the symbols `(`, `)` and `.`. Two folds with the same pattern of symbols but different pairing partners can still score high. Real structure-comparison tools (Infernal covariance models, BEAGLE, RNAforester) compare the actual base pairs. The report should describe this as "dot-bracket string similarity".
2. **The folds are predictions.** ViennaRNA's single lowest-energy fold has no pseudoknots and is less reliable for long RNAs (rRNA, up to about 3,000 nucleotides). Using the experimental 2D structure of the library chains would be a fairer test of the idea.
3. **Small detail:** the comment in `combined()` says dividing by the perfect score puts the two scores "on the same scale". Both scores already use the same scale (2 points per match), so that division does not change the ranking. It is harmless.
