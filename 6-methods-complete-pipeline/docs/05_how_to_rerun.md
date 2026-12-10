# How to re-run

## On this laptop (Windows, no installs needed)

You need Python with `numpy`, `pandas` and `pytest`, and the dataset unzipped in `data/data_splits/`.

```bash
python -m pytest -q -p no:cacheprovider tests
```

```bash
python -m method1.reproduce
```

```bash
python -m method1.report
```

- `reproduce` re-runs the data step, the sequence baseline, the random baseline and the TM-scores (about 25 minutes, mostly the sequence scores). The sequence scores are saved, so a second run is fast.
- `report` writes the comparison table and the SVG charts into `results/method1/`.

## To include the two Rfam methods

`cmscan` only runs on Linux or Mac, so the Rfam labels must come from the Colab run:

1. Unzip `method1_results.zip` (downloaded by notebook Step 13).
2. Run the reproduction with its `rfam_hits.csv` file:

```bash
python -m method1.reproduce --hits path/to/rfam_hits.csv
```

This re-scores all four methods here and prints the same statistics as notebook Step 9.

## The full notebook

Open `method1_rfam_infernal.ipynb` in Google Colab (CPU runtime) and run all cells. This is the only way to redo the cmscan scan itself.

## Method 3 and the reference points

```bash
python -m method3.reproduce
```

Add `--embeddings ribonanzanet2_mean_l2.npz` to also re-check the embedding rows. That file is inside `method3_results.zip`.

## Method 4

Needs ViennaRNA 2.8.0 (`pip install ViennaRNA==2.8.0`). Takes about 6 minutes on 20 cores.

```bash
python -m method4.reproduce
```

For Random, MMseqs2 and Oracle, see [08_reference_points.md](08_reference_points.md).
