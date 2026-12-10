"""
ve_trust_test_inputs.py - Kaggle script (CPU): final test of Step 2 (clean template copying, "jcleanord") on the
141 test RNAs of the group's runs, for john's and the selector's template lists.

Template lists: the group's chosen_templates.csv / chosen_templates_selector.csv (rnapro-inputs-test), embedded
below so the script needs no extra dataset. Queries, sequences, MSAs and natives: same rules as ve-rnapro-inputs.
Copying: clean_copy of ve-trust-inputs (secondary-structure-aware alignment, well-aligned stretches only, templates
covering < MIN_COV dropped), kept templates ordered by coverage. 5 template sets per RNA, as the group's runs.

Arms: jc = john + clean copying, sc = selector + clean copying. Baselines (john, selector with the group's plain
copying) are the group's existing test runs with the same RNAPro settings.

Outputs: trust_templates.pt, msa/, targets.csv, natives_c1.npz, template_quality.csv, trust_inputs.json
"""
import io

LISTS = {}   # filled in by the bundler: {"jc": csv text, "sc": csv text}


def main_test():
    import json
    import numpy as np
    import pandas as pd
    import torch
    base = load_base()
    base.pip("biopython==1.84", "ViennaRNA")
    build_usalign()
    WORK.mkdir(parents=True, exist_ok=True)
    info = {"min_cov": MIN_COV}

    seq_raw = {}
    for ln in open(base.find("dataset.jsonl")):
        r = json.loads(ln)
        seq_raw[r["chain_id"]] = r["sequence"]
    seq = {c: "".join(ch if ch in base.LETTERS else "A" for ch in s) for c, s in seq_raw.items()}
    lists = {arm: pd.read_csv(io.StringIO(txt)) for arm, txt in LISTS.items()}
    queries = sorted(set(lists["jc"].target_id))
    info["queries"] = len(queries)

    rmap = pd.read_csv(base.find("residue_map.tsv"), sep="\t", dtype={"chain_id": str, "cif_resname": str, "base": str},
                       keep_default_na=False, na_values=[""])
    rmap = {c: g for c, g in rmap.groupby("chain_id", sort=False)}
    ch_dir = next(d for d in INPUT.rglob("chains") if d.is_dir())
    cache = {}

    def c1(cid):
        if cid not in cache:
            names, xyz = base.read_chain(ch_dir / f"{cid}.pdb")
            out = np.full((len(seq[cid]), 3), np.nan)
            g = rmap[cid]
            k = g.cif_res_index.to_numpy()
            ok = (k >= 0) & (k < len(names))
            pos = g.seq_pos.to_numpy()[ok] - 1
            c = xyz[k[ok], base.C1]
            good = ~np.isnan(c[:, 0]) & (pos >= 0) & (pos < len(out))
            out[pos[good]] = c[good]
            cache[cid] = out
        return cache[cid]

    dirs = {d.name: d for d in INPUT.rglob("MSA*") if d.is_dir()}
    order = [dirs[k] for k in ("MSA_v2", "MSA") if k in dirs]
    by_seq = {}
    for d in order:
        for p in sorted(d.glob("*.fasta")):
            first = base.read_fasta(p, only_first=True)
            if first:
                by_seq.setdefault(first[0].replace("-", "").upper(), p)

    def msa_of(c):
        for d in order:
            p = d / f"{c}.MSA.fasta"
            if p.exists():
                return p
        return by_seq.get(seq[c])

    ss_cache = {}

    def ss(c):
        if c not in ss_cache:
            ss_cache[c] = dot_bracket(seq[c])
        return ss_cache[c]

    store, targets, quality, nat = {}, [], [], {}
    msa_dir = WORK / "msa"
    msa_dir.mkdir(exist_ok=True)
    missing_msa = []
    for n, q in enumerate(queries):
        lq = len(seq[q])
        m = msa_of(q)
        if m is None:
            missing_msa.append(q)
            continue
        native = c1(q)
        nat[f"seq_{q}"] = np.array(seq_raw[q])
        nat[f"c1_{q}"] = native
        for arm, lst in lists.items():
            picks = lst[lst.target_id == q].sort_values("rank").template.tolist()
            cl = []
            for t in picks:
                if t not in seq or t not in rmap:
                    continue
                xyz, cov = clean_copy(seq[q], seq[t], c1(t), ss(q), ss(t))
                cl.append((t, xyz, cov))
            kept = sorted([x for x in cl if x[2] >= MIN_COV], key=lambda x: -x[2])
            cs = [x[1] for x in kept] + [np.full((lq, 3), np.nan)] * (5 - len(kept))
            target = f"{q}-{arm}"
            store[target] = {"seq": seq[q], "xyz": np.stack(cs[:5], 1).astype(np.float32)}
            (msa_dir / f"{target}.MSA.fasta").write_text(m.read_text())
            targets.append({"target": target, "chain_id": q, "arm": arm, "sequence": seq[q], "length": lq, "n_templates_inf": 5})
            for slot, (t, xyz, cov) in enumerate(kept):
                quality.append({"chain_id": q, "arm": arm, "slot": slot, "template": t, "coverage": cov,
                                "tm_template": tm_fixed(seq[q], xyz, native, f"{q}_{arm}_{slot}") if slot == 0 else np.nan})
        if (n + 1) % 20 == 0:
            print(f"  {n + 1}/{len(queries)}", flush=True)

    torch.save(store, WORK / "trust_templates.pt")
    tg = pd.DataFrame(targets)
    tg.to_csv(WORK / "targets.csv", index=False)
    qd = pd.DataFrame(quality)
    qd.to_csv(WORK / "template_quality.csv", index=False)
    np.savez_compressed(WORK / "natives_c1.npz", chain_ids=np.array(sorted(tg.chain_id.unique())), **nat)
    kept = qd.groupby(["arm", "chain_id"]).size().unstack(0).reindex(tg.chain_id.unique()).fillna(0)
    info.update(targets=len(tg), missing_msa=missing_msa, templates_kept_mean=kept.mean().round(2).to_dict(),
                rnas_with_no_template_left=(kept == 0).sum().to_dict(),
                top_template_tm=qd[qd.slot == 0].groupby("arm").tm_template.mean().round(3).to_dict())
    (WORK / "trust_inputs.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main_test())
