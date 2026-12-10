"""
compare_test.py - final test: clean copying (ve-trust-test-run) vs the group's john / selector test runs.
    python compare_test.py
Writes ../outputs/ve-trust-test-run/test_results.md
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

O = Path(__file__).resolve().parent.parent / "outputs"
new = pd.read_csv(O / "ve-trust-test-run" / "scores.csv")
runs = {}
for name, d in [("john", "local-john"), ("selector", "local-selector")]:
    pc = pd.read_csv(O / d / "eval" / "per_candidate.csv")
    pc = pc[pc.candidate_id.str.endswith("_s0")]
    runs[name] = pc.pivot(index="target_id", columns="template", values="tm")
for arm, name in [("jc", "john + clean copying"), ("sc", "selector + clean copying")]:
    runs[name] = new[new.arm == arm].pivot(index="chain_id", columns="template_set", values="tm")
NONE = O / "ve-trust-none-run" / "scores.csv"
if NONE.exists():   # RNAPro with no template: one prediction per RNA (used for prediction 1 and best of 5)
    nn = pd.read_csv(NONE)
    runs["no template"] = nn.pivot(index="chain_id", columns="template_set", values="tm")
chains = sorted(set.intersection(*[set(r.dropna().index) for r in runs.values()]))
p1 = pd.DataFrame({k: r.loc[chains, 0] for k, r in runs.items()})
b5 = pd.DataFrame({k: r.loc[chains].max(1) for k, r in runs.items()})
ct = pd.read_csv(O / "alizeh-rnapro-inputs-test" / "chosen_templates.csv")
band_tm = ct[ct["rank"] == 1].set_index("target_id").tm_to_query.reindex(chains)

out = []
p = out.append
p(f"# Final test: clean template copying on the test RNAs ({len(chains)} RNAs)")
p("")
p("Prediction 1 = top template only; best of 5 = best of the 5 template sets. US-align C1', normalised by the native.")
p("")
p("| Setup | Prediction 1 TM | Best of 5 TM |")
p("|---|---|---|")
for k in p1.columns:
    p(f"| {k} | {p1[k].mean():.3f} | {b5[k].mean():.3f} |")
p("")
p("| Comparison (prediction 1) | Diff [95% CI] | better / same / worse | Wilcoxon p | Best-of-5 diff |")
p("|---|---|---|---|---|")
rng = np.random.default_rng(0)
pairs = [("john", "no template"), ("selector", "no template"), ("selector + clean copying", "no template"),
         ("john + clean copying", "no template")] if "no template" in runs else []
for a, b in pairs + [("john + clean copying", "john"), ("selector + clean copying", "selector"),
             ("selector + clean copying", "john"), ("selector + clean copying", "john + clean copying")]:
    d = (p1[a] - p1[b]).to_numpy()
    ci = np.percentile([rng.choice(d, len(d)).mean() for _ in range(5000)], [2.5, 97.5])
    w = (d > 0.005).sum(), (np.abs(d) <= 0.005).sum(), (d < -0.005).sum()
    p(f"| {a} vs {b} | {d.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | {w[0]} / {w[1]} / {w[2]} | "
      f"{wilcoxon(p1[a], p1[b]).pvalue:.3g} | {(b5[a] - b5[b]).mean():+.3f} |")
p("")
p("By quality of john's top template (prediction 1 TM):")
p("")
bands = pd.cut(band_tm, [-0.01, 0.3, 0.5, 0.7, 1.01], labels=["<0.3", "0.3-0.5", "0.5-0.7", ">0.7"])
p("| john top-template TM | RNAs | " + " | ".join(p1.columns) + " |")
p("|---|---|" + "---|" * len(p1.columns))
for bnd in bands.cat.categories:
    m = (bands == bnd).to_numpy()
    p(f"| {bnd} | {m.sum()} | " + " | ".join(f"{p1[k][m].mean():.3f}" for k in p1.columns) + " |")
(O / "ve-trust-test-run" / "test_results.md").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
