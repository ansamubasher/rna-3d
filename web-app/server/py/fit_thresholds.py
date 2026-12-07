"""
fit_thresholds.py - re-fits the confidence thresholds on the project's test RNAs (the ones the web app accepts).

Same method as the validation engine's calibration (src/evaluate.py, which fitted on 13 CASP15 targets):
  * truth label of a target from the TM-score of gRNAde's top pick: >= calib_tm_good -> high,
    >= calib_tm_ok -> medium, else low (cut-offs from config.yaml);
  * predictor: the raw perplexity of gRNAde's top pick, two thresholds (high_max_ppl <= medium_max_ppl);
  * the same grid of cut points as the engine's fit_thresholds(), and leave-one-target-out (LOTO) testing.

One change: the engine maximises plain accuracy. On the test RNAs 119 of 141 top picks are "high" (TM >= 0.45),
so plain accuracy is maximised by calling (almost) everything high, and its LOTO accuracy (0.816) is below the
always-"high" baseline (0.844). The thresholds here maximise BALANCED accuracy (mean recall over the three
labels), the usual objective for imbalanced classes; chance level is 1/3. The plain-accuracy fit is still
reported (engine's own functions) for comparison.

Input: the gRNAde scores already computed for the RNAPro models of the test RNAs
(kaggle/outputs/local-<run>/eval/per_candidate.csv: perplexity + TM-score per model). Nothing is re-scored.

Output: server/data/confidence_thresholds_test.json with
  * the final thresholds (fitted on all targets),
  * for every target, the thresholds fitted WITHOUT it (the web app uses these for that RNA, so the label
    shown for a test RNA never comes from thresholds fitted on that RNA),
  * LOTO accuracy, the always-majority baseline accuracy, a confusion table, and a check on the
    baseline (john-template) RNAPro run with the final thresholds.

Run with the validation engine's Python:
    <VE>/tools/venvs/rna/Scripts/python.exe server/py/fit_thresholds.py
"""
import contextlib
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_ve() -> Path:
    if os.environ.get("FOLDSCOPE_VE"):
        return Path(os.environ["FOLDSCOPE_VE"]).resolve()
    for d in [HERE, *HERE.parents]:
        if (d / "grenade" / "validation_engine" / "validate.py").exists():
            return (d / "grenade" / "validation_engine").resolve()
    sys.exit("validation_engine not found: set FOLDSCOPE_VE")


VE = find_ve()
sys.path.insert(0, str(VE / "src"))
sys.path.insert(0, str(VE))
os.chdir(VE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    from evaluate import fit_thresholds, loto_calibration, truth_label  # noqa: E402
    from prepare import load_config  # noqa: E402
    from rank import confidence_label  # noqa: E402

OUT = VE / "kaggle" / "outputs"
cfg = load_config(str(VE / "config.yaml"))
TM_GOOD, TM_OK = float(cfg["confidence"]["calib_tm_good"]), float(cfg["confidence"]["calib_tm_ok"])


def web_targets():
    """The test RNAs the web app accepts: both RNAPro runs (selector, john) have their structures."""
    df = pd.read_csv(OUT / "ve-rnapro-inputs" / "subset_all.csv")
    ok = [t for t in df.target_id
          if all((OUT / f"alizeh-rnapro-run-{r}-test" / f"cif_{r}_test" / f"{t}_sample_0_new.cif").exists()
                 for r in ("selector", "john"))]
    return set(ok), dict(zip(df.target_id, df.sequence.str.len()))


def top_picks(run: str, keep: set):
    """gRNAde's top pick per target = the lowest-perplexity model (the within-target z-score keeps that order)."""
    d = pd.read_csv(OUT / f"local-{run}" / "eval" / "per_candidate.csv")
    d = d[(d.engine_status == "ok") & d.target_id.isin(keep) & d.tm.notna()]
    top = d.loc[d.groupby("target_id").perplexity.idxmin()].sort_values("target_id")
    return top[["target_id", "perplexity", "tm"]].itertuples(index=False)


LEVELS = ("high", "medium", "low")


def labels(ppl, h, m):
    return np.where(ppl <= h, 0, np.where(ppl <= m, 1, 2))


def balanced_acc(pred, truth):
    return float(np.mean([np.mean(pred[truth == c] == c) for c in np.unique(truth)]))


def fit_balanced(ppl, truth):
    """fit_thresholds()'s grid (midpoints between observed perplexities), maximising balanced accuracy."""
    v = np.unique(ppl)
    cuts = np.r_[v[0] - 1e-6, (v[:-1] + v[1:]) / 2, v[-1] + 1e-6]
    best = (float(cuts[0]), float(cuts[-1]), -1.0)
    for i, h in enumerate(cuts):
        for m in cuts[i:]:
            a = balanced_acc(labels(ppl, h, m), truth)
            if a > best[2]:
                best = (float(h), float(m), a)
    return best


def main():
    keep, lengths = web_targets()
    rows = list(top_picks("selector", keep))
    ids = [r.target_id for r in rows]
    ppl = [float(r.perplexity) for r in rows]
    tm = [float(r.tm) for r in rows]
    truth = [truth_label(t, TM_GOOD, TM_OK) for t in tm]
    n = len(rows)
    print(f"{n} test RNAs (of {len(keep)} the web app accepts); truth labels: {dict(Counter(truth))}", flush=True)

    P, T = np.array(ppl), np.array([LEVELS.index(t) for t in truth])

    # for comparison: the engine's own plain-accuracy fit
    ph, pm, _ = fit_thresholds(ppl, truth)
    plain_loto = loto_calibration(ppl, truth)["loto_accuracy"]
    majority, maj_n = Counter(truth).most_common(1)[0]
    print(f"plain-accuracy fit (engine): high <= {ph:.4f}, medium <= {pm:.4f}; LOTO accuracy {plain_loto:.3f} "
          f"vs always-'{majority}' {maj_n / n:.3f}", flush=True)

    high, medium, train_bacc = fit_balanced(P, T)
    held = []
    for i in range(n):
        k = np.arange(n) != i
        h, m, _ = fit_balanced(P[k], T[k])
        held.append((h, m))
    pred = np.array([labels(P[i:i + 1], h, m)[0] for i, (h, m) in enumerate(held)])
    loto_bacc, loto_acc = balanced_acc(pred, T), float(np.mean(pred == T))
    loto_pred = [LEVELS[x] for x in pred]
    print(f"balanced fit: high <= {high:.4f}, medium <= {medium:.4f}; LOTO balanced accuracy {loto_bacc:.3f} "
          f"(chance 0.333), plain {loto_acc:.3f}", flush=True)
    confusion = {t: dict(Counter(p for p, tt in zip(loto_pred, truth) if tt == t)) for t in LEVELS}
    precision = {lv: (round(sum(1 for p, t in zip(loto_pred, truth) if p == lv and t == lv) / c, 4) if c else None)
                 for lv, c in Counter(loto_pred).items()}
    print(f"LOTO confusion (truth -> predicted): {confusion}; precision per label: {precision}", flush=True)

    # check on the other RNAPro run (john's templates): different models of the same RNAs, final thresholds
    jr = list(top_picks("john", keep))
    jT = np.array([LEVELS.index(truth_label(float(r.tm), TM_GOOD, TM_OK)) for r in jr])
    j_bacc = balanced_acc(labels(np.array([float(r.perplexity) for r in jr]), high, medium), jT) if jr else None
    print(f"john-template run with the final thresholds: balanced accuracy {j_bacc:.3f} over {len(jr)} RNAs", flush=True)

    res = {
        "source": "kaggle/outputs/local-selector/eval/per_candidate.csv (gRNAde perplexity + TM-score of every RNAPro model)",
        "method": "thresholds on the top pick's raw gRNAde perplexity, grid as in validation_engine/src/evaluate.py, "
                  "maximising balanced accuracy (mean recall over high/medium/low); leave-one-target-out testing",
        "tm_good": TM_GOOD, "tm_ok": TM_OK, "n_targets": n,
        "high_max_ppl": round(high, 4), "medium_max_ppl": round(medium, 4),
        "train_balanced_accuracy": round(train_bacc, 4), "loto_balanced_accuracy": round(loto_bacc, 4),
        "loto_accuracy": round(loto_acc, 4), "chance_balanced_accuracy": round(1 / len(set(truth)), 4),
        "loto_precision": precision, "truth_counts": dict(Counter(truth)), "loto_confusion": confusion,
        "john_run_balanced_accuracy": None if j_bacc is None else round(j_bacc, 4),
        "plain_accuracy_fit": {"high_max_ppl": round(ph, 4), "medium_max_ppl": round(pm, 4), "loto_accuracy": round(plain_loto, 4),
                               "majority_label": majority, "majority_accuracy": round(maj_n / n, 4)},
        "previous": {"fitted_on": "13 CASP15 targets", "high_max_ppl": float(cfg["confidence"]["high_max_ppl"]),
                     "medium_max_ppl": float(cfg["confidence"]["medium_max_ppl"])},
        "per_target": [{"target_id": t, "length": int(lengths.get(t, 0)), "top1_ppl": round(p, 6), "top1_tm": x,
                        "truth": tr, "loto_pred": lp, "loto_high_max_ppl": round(h, 4), "loto_medium_max_ppl": round(m, 4)}
                       for t, p, x, tr, lp, (h, m) in zip(ids, ppl, tm, truth, loto_pred, held)],
    }
    dst = HERE.parent / "data" / "confidence_thresholds_test.json"
    dst.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"wrote {dst}", flush=True)


if __name__ == "__main__":
    main()
