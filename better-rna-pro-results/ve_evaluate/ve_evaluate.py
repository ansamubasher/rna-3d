"""
ve_evaluate.py - Kaggle script (CPU): does the validation engine pick better RNAPro structures than RNAPro?

Every selection method ranks the SAME candidate pool of each RNA (the RNAPro models that every method could
score); the ground truth is never shown to any method.

Ground truth: as the group's rnapro_score.py and the competition: US-align (pylelab/USalign at 97325d3) on C1'
atoms only, TM-score normalised by the native (experimental) structure; native C1' from natives_c1.npz.

Methods (per RNA):
    engine             our validation engine: lowest gRNAde perplexity (= highest within-target z-score)
    rnapro_confidence  RNAPro's own ranking_score (its confidence head), highest first
    rnapro_plddt       RNAPro's mean pLDDT, highest first
    rnapro_default     RNAPro's prediction 1 (template top1, its best sample) = what RNAPro submits first
    random             expected TM of a random pick (exact: mean over the pool)
    oracle             the best TM in the pool (upper bound, not a usable method)
Pools:
    all   every candidate (5 template combinations x N samples)
    s0    one per template combination (sample rank 0) = the 5 predictions the group's runs had
Metrics: top-1 TM, best-of-5 TM (best of the method's top 5), selection loss, Spearman(score, TM);
paired Wilcoxon signed-rank and 95% bootstrap interval of the mean difference, per RNA.
Subsets: all RNAs, and RNAs whose PDB chain is in none of gRNAde's training / validation split lists (das).

Outputs (/kaggle/working): per_candidate.csv, per_target.csv, metrics.csv, paired_tests.csv, summary.md,
bar_top1_best5.png, ve_evaluate.json
"""
import json
import os
import subprocess
import sys
import tempfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path(os.environ.get("VEV_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("VEV_WORK", "/kaggle/working"))
TEMP = Path(os.environ.get("VEV_TEMP", "/kaggle/temp"))
USALIGN_COMMIT = "97325d3aad852f8a4407649f25e697bbaa17e186"
BIN = Path(os.environ["VEV_USALIGN"]) if os.environ.get("VEV_USALIGN") else TEMP / "USalign" / "USalign"
TITLE = os.environ.get("VEV_TITLE", "Validation engine on RNAPro (Private-Best-500M) candidates")
RES3 = {"A": "  A", "C": "  C", "G": "  G", "U": "  U"}
METHODS = ["oracle", "engine", "rnapro_confidence", "rnapro_plddt", "rnapro_default", "random"]
NAMES = {"oracle": "Oracle (best possible)", "engine": "Validation engine (ours)",
         "rnapro_confidence": "RNAPro confidence (ranking_score)", "rnapro_plddt": "RNAPro pLDDT",
         "rnapro_default": "RNAPro prediction 1", "random": "Random pick (expected)"}
PAIRS = [("engine", "rnapro_confidence"), ("engine", "rnapro_default"), ("engine", "rnapro_plddt"), ("engine", "random")]


def find(name, required=True):
    hits = sorted(INPUT.rglob(name))
    if not hits and required:
        sys.exit(f"{name} not found under {INPUT}")
    return hits[0] if hits else None


def write_pdb(path, seq, coords, keep=None):
    """C1'-only PDB, as the group's rnapro_score.py."""
    lines, k = [], 0
    for i, (c, xyz) in enumerate(zip(seq, coords)):
        if keep is not None and not keep[i]:
            continue
        k += 1
        lines.append(f"ATOM  {k:5d}  C1'{RES3.get(c, '  N')} A{i + 1:4d}    "
                     f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           C")
    Path(path).write_text("\n".join(lines) + "\nTER\nEND\n")


def tm_native(pred, native):
    out = subprocess.run([str(BIN), str(pred), str(native), "-atom", " C1'", "-outfmt", "2"],
                         capture_output=True, text=True).stdout.splitlines()
    rows = [l for l in out if l and not l.startswith("#")]
    return float(rows[0].split("\t")[3]) if rows else np.nan


def c1_of(cif, n):
    import biotite.structure.io.pdbx as pdbx
    a = pdbx.get_structure(pdbx.CIFFile.read(str(cif)), model=1)
    a = a[a.chain_id == a.chain_id[0]]
    out = np.full((n, 3), np.nan)
    for r in sorted(set(a.res_id)):
        m = (a.res_id == r) & (a.atom_name == "C1'")
        if m.any() and 1 <= r <= n:
            out[r - 1] = a[m].coord[0]
    return out


def expected_best_of_k(tm, k=5):
    """Exact expected max TM of k candidates drawn at random without replacement."""
    t = np.sort(np.asarray(tm))
    n = len(t)
    if n <= k:
        return float(t.max())
    from math import comb
    w = np.array([comb(i, k - 1) for i in range(n)], dtype=float) / comb(n, k)   # P(item i is the max)
    return float((w * t).sum())


def spearman(a, b):
    a, b = pd.Series(a), pd.Series(b)
    if a.nunique() < 2 or b.nunique() < 2:
        return np.nan
    return float(a.corr(b, method="spearman"))


def pick(g, method):
    """Order of the pool for one method (best first), or None for random / oracle."""
    if method == "engine":
        return g.sort_values(["perplexity", "candidate_id"]).index
    if method == "rnapro_confidence":
        return g.sort_values(["ranking_score", "candidate_id"], ascending=[False, True]).index
    if method == "rnapro_plddt":
        return g.sort_values(["plddt", "candidate_id"], ascending=[False, True]).index
    if method == "rnapro_default":                      # t0_s0 first, then t1_s0 ... (RNAPro's own submission order)
        return g.sort_values(["sample", "template"]).index
    if method == "oracle":
        return g.sort_values("tm", ascending=False).index
    return None


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    TEMP.mkdir(parents=True, exist_ok=True)
    global METHODS, PAIRS
    if not os.environ.get("VEV_SKIP_PIP"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "biotite==1.4.0"], check=False)
    if not BIN.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/pylelab/USalign.git", str(BIN.parent)], check=True)
        subprocess.run(["git", "-C", str(BIN.parent), "checkout", "-q", USALIGN_COMMIT], check=True)
        subprocess.run(["g++", "-static", "-O3", "-ffast-math", "-o", str(BIN), str(BIN.parent / "USalign.cpp"), "-lm"],
                       check=True)
    from scipy.stats import wilcoxon
    info = {}

    nat = np.load(find("natives_c1.npz"))
    ranked = pd.read_csv(find("ranked_grnade.csv"))
    models = next(d for d in INPUT.rglob("models") if d.is_dir() and any(d.iterdir()))

    # ---- one row per candidate: TM, RNAPro confidence, engine perplexity
    rows = []
    with tempfile.TemporaryDirectory(dir=TEMP) as tmp:
        tmp = Path(tmp)
        for tdir in sorted(d for d in models.iterdir() if d.is_dir()):
            tid = tdir.name
            if f"c1_{tid}" not in nat:
                continue
            seq, native = str(nat[f"seq_{tid}"]), nat[f"c1_{tid}"]
            write_pdb(tmp / "native.pdb", seq, native, keep=~np.isnan(native[:, 0]))
            for cif in sorted(tdir.glob("*.cif")):
                t, s = cif.stem.rsplit("__", 1)[1].split("_")
                r = {"target_id": tid, "candidate_id": cif.stem, "template": int(t[1:]), "sample": int(s[1:]),
                     "length": len(seq)}
                p = c1_of(cif, len(seq))
                r["tm"] = np.nan
                if np.isfinite(p).any():
                    write_pdb(tmp / "pred.pdb", seq, np.nan_to_num(p))
                    r["tm"] = tm_native(tmp / "pred.pdb", tmp / "native.pdb")
                j = cif.with_suffix(".json")
                if j.exists():
                    c = json.loads(j.read_text())
                    for k in ("ranking_score", "plddt", "ptm"):
                        v = c.get(k)
                        r[k] = float(v[0] if isinstance(v, list) else v) if v is not None else np.nan
                rows.append(r)
            print(f"{tid}: {sum(x['target_id'] == tid for x in rows)} candidates scored", flush=True)
    cand = pd.DataFrame(rows)
    eng = ranked[["candidate_id", "perplexity", "status"]].rename(columns={"status": "engine_status"})
    cand = cand.merge(eng, on="candidate_id", how="left")
    cand.to_csv(WORK / "per_candidate.csv", index=False)
    # runs without confidence JSONs (e.g. the group's cif-only outputs): drop the confidence methods, say so
    has_conf = "ranking_score" in cand and "plddt" in cand and cand[["ranking_score", "plddt"]].notna().any().all()
    if not has_conf:
        METHODS = [m for m in METHODS if m not in ("rnapro_confidence", "rnapro_plddt")]
        PAIRS = [p for p in PAIRS if p[1] in METHODS]
    info["rnapro_confidence_available"] = bool(has_conf)
    ok = cand.dropna(subset=["tm", "perplexity"] + (["ranking_score", "plddt"] if has_conf else []))
    ok = ok[ok.engine_status == "ok"]
    # RNAPro's released checkpoint may give the same confidence to every model (seen in the trial: pLDDT 50.0,
    # ranking_score 0.003 everywhere). Then its "pick" is just the tie-break (prediction 1); say so in the summary.
    for k in ("ranking_score", "plddt", "ptm"):
        if k in cand:
            info[f"distinct_{k}_values"] = int(cand[k].round(6).nunique())
    info["candidates"] = int(len(cand))
    info["candidates_every_method_scored"] = int(len(ok))
    info["targets"] = int(ok.target_id.nunique())

    # ---- gRNAde training overlap (PDB chain in the das train or validation split lists)
    seen = set()
    for f in INPUT.rglob("*_ids_das.txt"):
        if f.name.startswith(("train", "val")):
            for ln in f.read_text().split():
                p = ln.split("_")
                if len(p) >= 3:
                    seen.add(f"{p[0].upper()}_{p[-1]}")
    POOLS = ("all", "s0") if ok["sample"].max() > 0 else ("s0",)
    info["pools"] = list(POOLS)
    unseen = {t for t in ok.target_id.unique() if t.upper() not in seen and t not in seen}
    info["grnade_split_files_found"] = bool(seen)
    info["targets_unseen_by_grnade"] = len(unseen)

    # ---- per target, per pool, per method
    per = []
    for pool in POOLS:
        P = ok if pool == "all" else ok[ok["sample"] == 0]
        for tid, g in P.groupby("target_id"):
            if len(g) < 2:
                continue
            g = g.copy()
            oracle = g.tm.max()
            for m in METHODS:
                order = pick(g, m)
                if m == "random":
                    top1, best5 = g.tm.mean(), expected_best_of_k(g.tm)
                else:
                    top1, best5 = g.loc[order[0], "tm"], g.loc[order[:5], "tm"].max()
                score = {"engine": -g.perplexity, "rnapro_confidence": g.get("ranking_score"), "rnapro_plddt": g.get("plddt")}.get(m)
                per.append({"pool": pool, "target_id": tid, "method": m, "n_candidates": len(g), "top1_tm": top1,
                            "best5_tm": best5, "selection_loss": oracle - top1,
                            "spearman": spearman(score, g.tm) if score is not None else (1.0 if m == "oracle" else np.nan),
                            "unseen_by_grnade": tid in unseen})
    per = pd.DataFrame(per)
    per.to_csv(WORK / "per_target.csv", index=False)

    metrics, tests = [], []
    for pool in POOLS:
        for subset in ("all", "unseen"):
            d = per[(per.pool == pool) & ((subset == "all") | per.unseen_by_grnade)]
            if d.empty:
                continue
            for m in METHODS:
                x = d[d.method == m]
                metrics.append({"pool": pool, "subset": subset, "method": m, "targets": len(x),
                                "top1_tm": x.top1_tm.mean(), "best5_tm": x.best5_tm.mean(),
                                "selection_loss": x.selection_loss.mean(), "spearman": x.spearman.mean()})
            w = d.pivot(index="target_id", columns="method", values="top1_tm")
            rng = np.random.default_rng(1)
            for a, b in PAIRS:
                diff = (w[a] - w[b]).dropna().to_numpy()
                if len(diff) < 2:
                    continue
                bs = diff[rng.integers(0, len(diff), (2000, len(diff)))].mean(1)
                try:
                    p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else np.nan
                except ValueError:
                    p = np.nan
                tests.append({"pool": pool, "subset": subset, "a": a, "b": b, "targets": len(diff),
                              "mean_a": float(w[a].mean()), "mean_b": float(w[b].mean()), "difference": float(diff.mean()),
                              "ci_low": float(np.quantile(bs, 0.025)), "ci_high": float(np.quantile(bs, 0.975)),
                              "a_better": int((diff > 0.01).sum()), "same": int((abs(diff) <= 0.01).sum()),
                              "b_better": int((diff < -0.01).sum()), "wilcoxon_p": p})
    metrics, tests = pd.DataFrame(metrics), pd.DataFrame(tests)
    metrics.to_csv(WORK / "metrics.csv", index=False)
    tests.to_csv(WORK / "paired_tests.csv", index=False)

    # ---- summary
    md = [f"# {TITLE}", "",
          f"RNAs: {info['targets']} | candidates scored by every method: {info['candidates_every_method_scored']} "
          f"of {info['candidates']} | RNAs gRNAde never saw (das train/val): {info['targets_unseen_by_grnade']}", "",
          "TM-score: US-align on C1', normalised by the experimental structure (as the competition).", ""]
    if info.get("distinct_ranking_score_values", 2) <= 1 or info.get("distinct_plddt_values", 2) <= 1:
        md += [f"**Note:** RNAPro's confidence head gave the same value to every candidate "
               f"(distinct ranking_score values: {info.get('distinct_ranking_score_values')}, distinct pLDDT values: "
               f"{info.get('distinct_plddt_values')}), so 'RNAPro confidence' and 'RNAPro pLDDT' carry no information "
               "and fall back to the tie-break (RNAPro's prediction 1).", ""]
    for pool, title in (("all", "All RNAPro candidates (5 template sets x N samples)"),
                        ("s0", "RNAPro's 5 predictions only (one per template set)")):
        for subset in ("all", "unseen"):
            x = metrics[(metrics.pool == pool) & (metrics.subset == subset)]
            if x.empty:
                continue
            md += [f"## {title} - {'all RNAs' if subset == 'all' else 'RNAs unseen by gRNAde'}", "",
                   "| Method | RNAs | Top-1 TM | Best-of-5 TM | Selection loss | Spearman |", "|---|---|---|---|---|---|"]
            for _, r in x.iterrows():
                md.append(f"| {NAMES[r.method]} | {r.targets} | {r.top1_tm:.3f} | {r.best5_tm:.3f} | "
                          f"{r.selection_loss:.3f} | {r.spearman:.3f} |")
            y = tests[(tests.pool == pool) & (tests.subset == subset)]
            md += ["", "| Comparison (top-1 TM) | Difference [95% CI] | A better / same / B better | Wilcoxon p |",
                   "|---|---|---|---|"]
            for _, r in y.iterrows():
                md.append(f"| {NAMES[r.a]} vs {NAMES[r.b]} | {r.difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] | "
                          f"{r.a_better} / {r.same} / {r.b_better} | {r.wilcoxon_p:.4g} |")
            md.append("")
    (WORK / "summary.md").write_text("\n".join(md))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = metrics[(metrics.pool == POOLS[0]) & (metrics.subset == "all")]
        fig, ax = plt.subplots(figsize=(9, 3.8), facecolor="#fcfcfb")
        i = np.arange(len(x))
        ax.bar(i - 0.2, x.top1_tm, 0.38, color="#2a78d6", label="Top-1 TM-score")
        ax.bar(i + 0.2, x.best5_tm, 0.38, color="#eb6834", label="Best-of-5 TM-score")
        for k, (a, b) in enumerate(zip(x.top1_tm, x.best5_tm)):
            ax.text(k - 0.2, a + 0.01, f"{a:.2f}", ha="center", fontsize=7)
            ax.text(k + 0.2, b + 0.01, f"{b:.2f}", ha="center", fontsize=7)
        short = {"oracle": "Oracle", "engine": "Engine (ours)", "rnapro_confidence": "RNAPro conf.",
                 "rnapro_plddt": "RNAPro pLDDT", "rnapro_default": "RNAPro pred. 1", "random": "Random"}
        ax.set_xticks(i, [short[m] for m in x.method], fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Mean over RNAs")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
        ax.set_title("Picking among RNAPro's candidates", loc="left")
        fig.tight_layout()
        fig.savefig(WORK / "bar_top1_best5.png", dpi=150)
    except Exception as e:                                  # a plot must never fail the evaluation
        info["plot_error"] = str(e)
    (WORK / "ve_evaluate.json").write_text(json.dumps(info, indent=2, default=str))
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
