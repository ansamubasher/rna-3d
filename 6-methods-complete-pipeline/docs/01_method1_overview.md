# Method 1 in plain words

## The idea

To predict the 3D shape of a new RNA, we look for an RNA **we already know the shape of** and copy its shape. The known RNA is called a **template**.

Method 1 finds templates by **RNA family**:

1. **Rfam** is a public database of RNA families (for example tRNA and 5S rRNA). Each family has a model of its usual sequence *and* of which bases pair together.
2. **Infernal** is the program that uses these models. Its `cmscan` command tells us which family an RNA belongs to.
3. If the new RNA is in family X, we take library RNAs that are also in family X, rank them by sequence similarity, and keep the best 5.

## The pipeline

```
new RNA sequence
     │
     ▼
cmscan (Infernal + Rfam)  ──►  Rfam family, for example "tRNA"
     │
     ▼
library RNAs in the same family
     │
     ▼
leakage filter: remove itself, the same PDB entry and the same team family
     │
     ▼
rank by sequence alignment score  ──►  top 5 templates
     │
     ▼
copy the template's C1′ atom positions onto the new RNA
     │
     ▼
score against the true shape with TM-score (0.45 or more = same overall fold)
```

## The data

| Part | Chains | Used for |
|---|---|---|
| train | 1,549 | the template library |
| test | 176, of which 166 are used (10 `borderline` chains are left out) | the queries we test on |
| val | 159 | not used by this method |

## The four things we compare

| Name | What it does |
|---|---|
| **Rfam only** | Only same-family templates. No family means no template, scored as 0 |
| **Rfam + fallback** | Same-family templates first. Empty places are filled by plain sequence search. A real system would use this one |
| **Sequence alignment** | Baseline: the 5 most similar sequences in the library |
| **Random** | Baseline: 5 random library chains (seed 42) |

## Two ways to read a score

- **First-ranked:** the score of the #1 template. This is what a real system would get.
- **Best of 5:** the best of the 5 templates. This "cheats" by looking at the true shape, so it is only an upper limit.
