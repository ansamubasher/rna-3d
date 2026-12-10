# The three reference points, and every method on one scale

Code: `baselines/`. Results: `results/baselines/`.

## What each reference point is

| Reference | Role | How it works here |
|---|---|---|
| **Random** | Floor | 5 random allowed library chains (seed 42). Tells us whether a method beats chance |
| **MMseqs2** | The paper's baseline | `mmseqs easy-search --search-type 3 -s 7.5 -e 10` (nucleotide search, sensitive settings, MMseqs2 release 18-8cc5c). Hits ranked by bit score. No hit means no template (score 0) |
| **Oracle** | Ceiling | Scores **every** allowed library template for each query (257,062 pairs) and keeps the best. This is the best any method could do with this library |

All three use the same leakage filter, alignment, coordinate copy and TM-score as the methods. So the comparison is fair.

> **Not the same as "best of 5 (oracle)".** The notebooks' "best of 5" only looks at a method's own 5 picks. The Oracle here looks at **all** allowed templates.

## Every method on one scale (166 test RNAs, #1 template)

"Gap closed" puts each method between Random (0%) and Oracle (100%).

| Method | Role | Mean TM | Median TM | Same fold (≥ 0.45) | Gap closed |
|---|---|---|---|---|---|
| Random | floor | 0.098 | 0.092 | 0.0% | 0% |
| MMseqs2 | paper baseline | 0.117 | 0.000 | 14.5% | 6% |
| Method 3: embedding, plain | method | 0.133 | 0.106 | 4.2% | 12% |
| Method 1: Rfam only | method | 0.187 | 0.000 | 24.1% | 29% |
| Method 3: embedding, standardised | method | 0.212 | 0.121 | 13.9% | 37% |
| Method 4: structure only | method | 0.217 | 0.115 | 15.7% | 39% |
| 4-mer word counts | extra check | 0.220 | 0.120 | 16.9% | 40% |
| Method 4: structure + sequence | method | 0.295 | 0.152 | 25.9% | 64% |
| Sequence alignment | team baseline | 0.297 | 0.162 | 26.5% | 65% |
| **Method 1: Rfam + fallback** | method | **0.298** | **0.163** | **26.5%** | **66%** |
| Oracle | ceiling | 0.403 | 0.316 | 31.9% | 100% |

![All methods between the reference points](../results/baselines/chart_reference_ladder.svg)

The Method 1 and Method 3 embedding rows come from the Colab runs. Everything else, including all of Method 4, was computed on this laptop.

## What this tells us

1. **MMseqs2 is a weak baseline here.** It found a template for only 31 of 166 RNAs, because its search only reports close matches (all hits had 69–100% identity). On average it is barely above random. Where it does find a hit, the hit is good: 14.5% of all RNAs reach the same fold. Every team method beats it on the mean.
2. **No method beats plain sequence alignment.** Methods 1 and 4 tie with it, and Method 3 is below it.
3. **The ceiling is low.** Even the Oracle reaches a same-fold template for only **53 of 166** RNAs (31.9%). For the other 113, **no** template in the library is good enough with this pipeline. Better retrieval cannot fix those; it needs more templates or another approach, such as local motifs.
4. **There is still room to improve.** Sequence alignment and Rfam + fallback reach about 65% of the way from random to the Oracle (0.298 vs 0.403). Sequence alignment's #1 pick is the Oracle's pick (or equally good) for only 10.8% of RNAs. Better **ranking** of the templates already found could gain up to about 0.1 TM.

## Statistics (paired, 166 RNAs)

| Comparison | Mean difference | 95% CI | p-value |
|---|---|---|---|
| Oracle vs sequence alignment | +0.106 | +0.092 to +0.121 | < 0.001 |
| Sequence alignment vs MMseqs2 | +0.180 | +0.153 to +0.211 | < 0.001 |
| 4-mer vs MMseqs2 | +0.103 | +0.071 to +0.134 | < 0.001 |
| MMseqs2 vs random | +0.019 | −0.021 to +0.063 | see note |

Note: MMseqs2 vs random has a mean CI that includes 0, so MMseqs2 is not reliably better than random **on average**. Its Wilcoxon test even favours random, because random beats MMseqs2's score of 0 on the 135 RNAs it gives no template.

Full lines: `results/baselines/statistics.txt`. Per-RNA scores: `results/baselines/per_query_first_ranked.csv`.

## Re-run

```bash
python -m baselines.oracle
```

```bash
python -m baselines.mmseqs2 --mmseqs tools/mmseqs/mmseqs.bat
```

```bash
python -m baselines.compare
```

The Oracle takes about 22 minutes on 20 CPU cores. MMseqs2 takes under a minute. It needs `mmseqs-win64.zip` (release 18-8cc5c) unzipped in `tools/`.
