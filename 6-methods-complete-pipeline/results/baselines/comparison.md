| Method | Role | Mean TM (#1) | Median TM (#1) | Same fold (≥ 0.45) | Gap closed |
|---|---|---|---|---|---|
| Random | lower reference | 0.098 | 0.092 | 0.0% | 0% |
| MMseqs2 | paper baseline | 0.117 | 0.000 | 14.5% | 6% |
| Method 3: embedding (plain) | method (Colab numbers) | 0.133 | 0.106 | 4.2% | 12% |
| Method 1: Rfam only | method (Colab numbers) | 0.187 | 0.000 | 24.1% | 29% |
| Method 3: embedding, standardised | method (Colab numbers) | 0.212 | 0.121 | 13.9% | 37% |
| Method 4: structure only | method (re-run here) | 0.217 | 0.115 | 15.7% | 39% |
| 4-mer composition | extra check (re-run here) | 0.220 | 0.120 | 16.9% | 40% |
| Method 4: structure + sequence | method (re-run here) | 0.295 | 0.152 | 25.9% | 64% |
| Sequence alignment | team baseline (shared) | 0.297 | 0.162 | 26.5% | 65% |
| Method 1: Rfam + fallback | method (Colab numbers) | 0.298 | 0.163 | 26.5% | 66% |
| Oracle | upper reference | 0.403 | 0.316 | 31.9% | 100% |
