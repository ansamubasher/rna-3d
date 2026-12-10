# Method 1 code review

I checked every step of `method1_rfam_infernal.ipynb`. For each step: what it does, how I checked it, and the verdict.

**Overall verdict: the code is correct.** I found no bug that changes the results. There are some small things worth fixing before the final report (listed at the end).

## Step by step

| Step | What it does | How I checked it | Verdict |
|---|---|---|---|
| 1. Setup | Installs Infernal 1.1.5 and builds US-align at a fixed version | Read the code. The fixed version is good for reproducibility | ✅ OK |
| 2. Rfam download | Downloads `Rfam.cm` and `Rfam.clanin`, runs `cmpress` | Read the code. 4,227 families is a normal Rfam size | ✅ OK, but the Rfam release number is not saved (see below) |
| 3. Data | Loads 1,884 chains and reads the C1′ atoms | Re-ran it here. Same counts: 1,549 train, 176 test, 159 val, 166 queries, 0.976 resolved | ✅ Same as notebook |
| 4a. Leakage filter | Removes the query itself, the same PDB entry and the same team family | Tests on made-up data. Also confirmed that **no team family is in both train and test** | ✅ Correct |
| 4b. Alignment | Aligns two sequences with free end gaps | Compared with a slow textbook version on 80 random cases. Same score every time, and the traceback is always optimal | ✅ Correct |
| 4c. TM-score | Runs US-align with `-TMscore 1` and reads TM2 (normalized by the true structure) | Rebuilt the same calculation in Python. It gives **exactly** the notebook's 5 example scores (0.549, 0.476, 0.549, 0.527, 0.472) | ✅ Correct |
| 5. Sequence baseline | Scores every query against every library chain | Re-ran it here (see results) | ✅ Same as notebook |
| 6. cmscan | Scans all chains with Rfam's recommended settings | Compared with Rfam's official guide: `--cut_ga --rfam --nohmmonly --fmt 2 --clanin` and `-Z` = 2 × total length ÷ 10⁶ | ✅ Matches the guide |
| 7. Read labels | Reads the table and drops `=` (overlapping, weaker) hits and `-` strand hits | Tests with a sample table in the real Infernal format. Column numbers are right | ✅ Correct |
| 8. Retrieval | Same-Rfam-family templates, leakage filter, rank by sequence score, keep top 5 | Tests on made-up data: leaks never come back, fallback fills up to 5 with no duplicates | ✅ Correct |
| 9. Results and statistics | Mean TM, share ≥ 0.45, bootstrap CI, Wilcoxon | Re-ran the baselines here. Rewrote Wilcoxon without scipy and checked it against a brute-force count | ✅ Same as notebook |
| 11. RNAPro file | Writes 5 templates per query; fills blanks | 13,951 rows = total length of the 166 queries. Tests: no blanks, known atoms unchanged | ✅ Correct |
| 12. New sequence search | Runs cmscan on one new sequence | Read the code. The 5 example identities and coverages match exactly when recomputed here | ✅ OK |

## Things worth fixing (they do not change the results)

1. **Save the Rfam release number.** The notebook downloads `CURRENT`, which changes over time. Add one line to save it, for example download `https://ftp.ebi.ac.uk/pub/databases/Rfam/CURRENT/README` and keep it with the results.
2. **Some report numbers are not printed by the notebook.** The report gives: 126 families, "up to 123 team families", 0.554 / 0.551 / 0.090 on the 56 queries, 71.4%, and 0.168 / 3.6% on the 110 queries. The notebook never prints these. I checked by arithmetic that they agree with the printed totals (for example 0.187 × 166 = 0.554 × 56), but a cell that prints them would make the report fully traceable. The random-baseline number (0.090) cannot be checked this way.
3. **Why Rfam and sequence alignment tie so often.** Inside a family, the notebook ranks templates by the *same* sequence score that the sequence baseline uses. So Rfam can only pick something different when the best sequence match is **outside** the query's Rfam family. This explains the 157 ties out of 166. It is fine, but the report should say it plainly: in this design Method 1 is "sequence search limited to the same Rfam family".
4. **Only one random draw.** The random baseline uses one draw (seed 42). Several draws (for example 10) would give a steadier random number. This is optional.
5. **The Step 12 demo is not a test.** The example tRNA is itself in the library (identity 1.000), so it only shows the code runs.

## Not a problem, just good to know

- 31 test chains come from a PDB entry that also has train chains. The leakage filter removes these per query, and a test confirms it.
- The 159 `val` chains are not used. That is fine for this method, which has nothing to tune.
