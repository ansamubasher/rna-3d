"""
analyze.py - Steps 1 and 2 results from the ve-trust-run output (scores.csv) and ve-trust-inputs output
(template_quality.csv). Writes results.md next to the given output folder.

    python analyze.py <folder with scores.csv and template_quality.csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

D = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
s = pd.read_csv(next(D.rglob("scores.csv")))
q = pd.read_csv(next(D.rglob("template_quality.csv")))
out = []
p = lambda x="": out.append(x)

t0 = s[s.template_set == 0].pivot(index="chain_id", columns="arm", values="tm")
tq0 = q[q.slot == 0].pivot(index="chain_id", columns="arm", values="tm_template")
cov0 = q[q.slot == 0].pivot(index="chain_id", columns="arm", values="coverage")
chains = t0.dropna().index
p(f"# Steps 1 and 2 on the practice set ({len(chains)} validation RNAs with every arm scored)")
p()
p("TM-score: US-align on C1', normalised by the experimental structure. Prediction 1 = template set 0 (top template only).")
p()

def paired(a, b):
    d = (t0.loc[chains, a] - t0.loc[chains, b])
    w = int((d > 0.005).sum()), int((d.abs() <= 0.005).sum()), int((d < -0.005).sum())
    try:
        pv = wilcoxon(t0.loc[chains, a], t0.loc[chains, b]).pvalue
    except ValueError:
        pv = np.nan
    return d.mean(), w, pv

# ---------------------------------------------------------------- Step 1
p("## Step 1: trust curve (prediction 1)")
p()
p("| Arm | Template TM (as given to RNAPro) | Template coverage | RNAPro TM | vs no template | better / same / worse | Wilcoxon p |")
p("|---|---|---|---|---|---|---|")
order = ["none", "john", "jmask", "jclean", "jcleanord", "nat40", "nat60", "nat80", "native"]
for a in [x for x in order if x in t0.columns]:
    m, w, pv = paired(a, "none") if a != "none" else (0.0, ("-", "-", "-"), np.nan)
    p(f"| {a} | {tq0.loc[chains, a].mean():.3f} | {cov0.loc[chains, a].mean():.2f} | {t0.loc[chains, a].mean():.3f} | "
      f"{m:+.3f} | {w[0]} / {w[1]} / {w[2]} | {pv:.3g} |")
p()

# curve with all real + synthetic points binned by template TM
pts = pd.concat([pd.DataFrame({"tm_template": tq0.loc[chains, a], "gain": t0.loc[chains, a] - t0.loc[chains, "none"], "arm": a})
                 for a in t0.columns if a != "none"])
bins = [-0.01, 0.3, 0.5, 0.7, 0.9, 1.01]
pts["band"] = pd.cut(pts.tm_template, bins, labels=["<0.3", "0.3-0.5", "0.5-0.7", "0.7-0.9", ">0.9"])
g = pts.groupby("band", observed=False).agg(n=("gain", "size"), template_tm=("tm_template", "mean"), gain=("gain", "mean"),
                                             frac_helped=("gain", lambda x: (x > 0.02).mean()))
p("Gain over no template by template quality (all arms pooled, each chain x arm is one point):")
p()
p("| Template TM band | Points | Mean template TM | Mean RNAPro gain | Share helped (>+0.02) |")
p("|---|---|---|---|---|")
for b, r in g.iterrows():
    p(f"| {b} | {int(r.n)} | {r.template_tm:.3f} | {r.gain:+.3f} | {r.frac_helped:.2f} |")
p()
thr = next((b for b, r in g.iterrows() if r.n >= 3 and r.gain >= 0.03), None)
p(f"Trust line T (first band where templates add >= +0.03 TM on average): **{thr}**")
p()
m, w, pv = paired("john", "none")
p(f"Reason A check (john vs no template): {m:+.3f} TM, {w[0]} better / {w[1]} same / {w[2]} worse, p = {pv:.3g}.")
p()

# ---------------------------------------------------------------- Step 2
p("## Step 2: cleaner template copying (same john templates)")
p()
p("| Change vs john (prediction 1) | Mean diff | better / same / worse | Wilcoxon p | RNAs with john TM >= 0.8: mean diff (n) |")
p("|---|---|---|---|---|")
good = chains[t0.loc[chains, "john"] >= 0.8]
for a in ["jmask", "jclean", "jcleanord"]:
    if a in t0.columns:
        m, w, pv = paired(a, "john")
        hg = (t0.loc[good, a] - t0.loc[good, "john"]).mean() if len(good) else np.nan
        p(f"| {a} | {m:+.3f} | {w[0]} / {w[1]} / {w[2]} | {pv:.3g} | {hg:+.3f} ({len(good)}) |")
p()
p("Template sets (1 = top template only ... 5 = top 1-5), mean RNAPro TM:")
p()
s5 = s[s.arm.isin(["john", "jmask", "jclean"]) & s.chain_id.isin(chains)]
tab = s5.pivot_table(index="arm", columns="template_set", values="tm", aggfunc="mean")
p("| Arm | " + " | ".join(f"set {k + 1}" for k in tab.columns) + " | best of 5 |")
p("|---|" + "---|" * (len(tab.columns) + 1))
for a, r in tab.iterrows():
    b5 = s5[s5.arm == a].groupby("chain_id").tm.max().mean()
    p(f"| {a} | " + " | ".join(f"{v:.3f}" for v in r) + f" | {b5:.3f} |")
p()
kept = q[(q.arm == "jclean") & (q.template != "-")].groupby("chain_id").size().reindex(chains, fill_value=0)
p(f"jclean kept {kept.mean():.1f} of 5 templates per RNA on average; {int((kept == 0).sum())} RNAs had none left (ran with no template).")
p()
p("Decision rule (plan): keep a change if it raises prediction-1 TM by >= 0.01 without hurting RNAs that already do well.")
for a in ["jmask", "jclean", "jcleanord"]:
    if a in t0.columns:
        m, _, _ = paired(a, "john")
        hg = (t0.loc[good, a] - t0.loc[good, "john"]).mean() if len(good) else 0.0
        verdict = "KEEP" if m >= 0.01 and hg >= -0.005 else "do not keep"
        p(f"- {a}: {m:+.3f} overall, {hg:+.3f} on john >= 0.8 -> **{verdict}**")
p()
p("## Per-RNA prediction-1 TM")
p()
cols = [c for c in order if c in t0.columns]
p("| RNA | length | " + " | ".join(cols) + " |")
p("|---|---|" + "---|" * len(cols))
L = s.drop_duplicates("chain_id").set_index("chain_id").length
for c in chains:
    p(f"| {c} | {L[c]} | " + " | ".join(f"{t0.loc[c, a]:.2f}" for a in cols) + " |")

(D / "results.md").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
