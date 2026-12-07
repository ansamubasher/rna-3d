"""
bridge.py - connects the FoldScope web server to the project's real Python code.

Run with the validation engine's Python (validation_engine/tools/venvs/rna). Every command prints ONE JSON
object as the last line of stdout; errors print {"error": "..."} and exit 1.

    fold       --sequence S                         ViennaRNA RNAfold (MFE dot-bracket, kcal/mol)
    templates  --sequence S                         john's template search over the 1,549 training chains (live),
                                                    or, for the group's test RNAs, the templates the group used
    rnapro     --sequence S --out_dir D             the group's real RNAPro structures for a test RNA (precomputed on
                                                    Kaggle GPUs), copied to D/ours and D/baseline; {"source": "none"} otherwise
    validate   --sequence S --ours D1 [--baseline D2] --out_dir D
                                                    the gRNAde validation engine (validation_engine/validate.py's steps):
                                                    perplexity, z-score, rank, p(true nt) per residue; writes
                                                    D/model_<rank>.pdb with B-factor = 100 * p(true nt)

Paths: FOLDSCOPE_VE (validation_engine folder) and FOLDSCOPE_CHAINS (server/data/chains.json), with defaults
relative to this file (web-fyp and grenade side by side).
"""
import argparse
import contextlib
import importlib.util
import io
import json
import logging
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VE = Path(os.environ.get("FOLDSCOPE_VE", HERE.parents[2] / "grenade" / "validation_engine")).resolve()
CHAINS = Path(os.environ.get("FOLDSCOPE_CHAINS", HERE.parent / "data" / "chains.json")).resolve()
OUT = VE / "kaggle" / "outputs"
RUNS = {"ours": "selector", "baseline": "john"}          # template source of each RNAPro run


def emit(obj):
    print(json.dumps(obj, default=lambda x: float(x) if isinstance(x, np.floating) else str(x)), flush=True)


def test_match(seq):
    """The group's test chain with this exact sequence that has RNAPro outputs, or None."""
    import pandas as pd
    p = OUT / "ve-rnapro-inputs" / "subset_all.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    hits = df[df.sequence == seq].target_id.tolist()
    for tid in hits:
        if all((OUT / f"alizeh-rnapro-run-{t}-test" / f"cif_{t}_test" / f"{tid}_sample_0_new.cif").exists()
               for t in RUNS.values()):
            return tid
    return None


# ------------------------------------------------------------------------------------------------- fold
def cmd_fold(a):
    import RNA
    db, mfe = RNA.fold(a.sequence)
    emit({"dotBracket": db, "mfe": round(float(mfe), 2), "tool": f"ViennaRNA {RNA.__version__} RNAfold"})


# ------------------------------------------------------------------------------------------------- templates
def john_search(seq, k=5):
    spec = importlib.util.spec_from_file_location("vri", VE / "kaggle" / "ve_rnapro_inputs" / "ve_rnapro_inputs.py")
    vri = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vri)
    from Bio.Align import PairwiseAligner
    lib = [c for c in json.loads(CHAINS.read_text(encoding="utf-8")) if c["split"] == "train"]
    al = PairwiseAligner()
    al.match_score, al.mismatch_score, al.open_gap_score, al.extend_gap_score = vri.MATCH, vri.MISMATCH, vri.GAP_OPEN, vri.GAP_EXT
    tlen = np.array([len(c["seq"]) for c in lib])
    F = np.array([vri.rna_features(c["seq"]) for c in lib])
    Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
    fq = np.array(vri.rna_features(seq))
    fq = fq / (np.linalg.norm(fq) + 1e-12)
    kq = {seq[j:j + 3] for j in range(len(seq) - 2)}
    S = np.zeros(len(lib), dtype=np.float32)
    for ti in np.nonzero(vri.length_ok(len(seq), tlen))[0]:
        t = lib[ti]["seq"]
        al.mode = "global"
        g = al.score(seq, t)
        al.mode = "local"
        loc = al.score(seq, t)
        norm = 2.0 * min(len(seq), len(t))
        kt = {t[j:j + 3] for j in range(len(t) - 2)}
        u = len(kq | kt)
        S[ti] = max(0.4 * g / norm + 0.3 * loc / norm + 0.2 * float(fq @ Fn[ti]) + 0.1 * (len(kq & kt) / u if u else 0), 0)
    picks = vri.final_five(S, np.ones(len(lib), bool), Fn, top_n=k) if (S > 0).any() else []
    return [{"chainId": lib[i]["id"], "score": round(float(S[i]), 4)} for i in picks], int((S > 0).sum()), len(lib)


def cmd_templates(a):
    import pandas as pd
    tid = test_match(a.sequence)
    if tid:
        src = OUT / "alizeh-rnapro-inputs-test"
        res = {"source": "group", "matched": tid}
        for key, f in (("selected", "chosen_templates_selector.csv"), ("baseline", "chosen_templates.csv")):
            d = pd.read_csv(src / f)
            d = d[d.target_id == tid].sort_values("rank")
            res[key] = [{"chainId": r.template, "score": round(float(r.john_score), 4)} for r in d.itertuples()]
        emit(res)
        return
    hits, pool, n = john_search(a.sequence)
    emit({"source": "john_live", "matched": None, "baseline": hits, "poolSize": pool, "libraryChains": n})


# ------------------------------------------------------------------------------------------------- rnapro
def cmd_rnapro(a):
    import pandas as pd
    tid = test_match(a.sequence)
    if not tid:
        emit({"source": "none"})
        return
    out = Path(a.out_dir)
    res = {"source": "rnapro", "matched": tid, "sets": {}}
    for key, tag in RUNS.items():
        d = out / key
        d.mkdir(parents=True, exist_ok=True)
        ev = OUT / f"local-{tag}" / "eval" / "per_candidate.csv"
        tm = pd.read_csv(ev).set_index("candidate_id").tm.to_dict() if ev.exists() else {}
        models = []
        for k in range(5):
            src = OUT / f"alizeh-rnapro-run-{tag}-test" / f"cif_{tag}_test" / f"{tid}_sample_{k}_new.cif"
            if src.exists():
                dst = d / f"model_{k + 1}.cif"
                shutil.copy(src, dst)
                t = tm.get(f"{tid}__t{k}_s0")
                models.append({"modelIndex": k + 1, "file": str(dst), "templates": f"top1-{k + 1}" if k else "top1",
                               "tm": None if t is None or pd.isna(t) else round(float(t), 4)})
        res["sets"][key] = {"templateSource": tag, "models": models}
    emit(res)


# ------------------------------------------------------------------------------------------------- validate
def write_pdb_with_bfactors(src, dst, p_true, title):
    """Structure file (PDB or mmCIF) -> PDB with B-factor = 100 * p(true nt) per residue (position order)."""
    import biotite.structure as struc
    import biotite.structure.io.pdb as pdb
    import biotite.structure.io.pdbx as pdbx
    s = str(src).lower()
    if s.endswith((".cif", ".mmcif")):
        atoms = pdbx.get_structure(pdbx.CIFFile.read(str(src)), model=1, extra_fields=["b_factor"])
    else:
        atoms = pdb.PDBFile.read(str(src)).get_structure(model=1, extra_fields=["b_factor"])
    atoms = atoms[atoms.chain_id == atoms.chain_id[0]]
    atoms = atoms[~atoms.hetero]
    starts = struc.get_residue_starts(atoms)
    b = np.zeros(atoms.array_length())
    for i, st in enumerate(starts):
        en = starts[i + 1] if i + 1 < len(starts) else atoms.array_length()
        p = p_true[i] if i < len(p_true) else None
        b[st:en] = 0.0 if p is None else 100.0 * p
    atoms.b_factor = b
    atoms.chain_id[:] = "A"
    f = pdb.PDBFile()
    f.set_structure(atoms)
    lines = [f"TITLE     {title[:70]}", "REMARK   1 B-FACTOR = 100 * P(TRUE NUCLEOTIDE) FROM THE GRNADE VALIDATION ENGINE"]
    Path(dst).write_text("\n".join(lines) + "\n" + "\n".join(f.lines) + "\n", encoding="utf-8")


def cmd_validate(a):
    sys.path.insert(0, str(VE / "src"))
    sys.path.insert(0, str(VE))
    os.chdir(VE)                                             # config.yaml uses paths relative to the engine
    with contextlib.redirect_stdout(io.StringIO()):          # keep stdout for the JSON line
        from prepare import load_config, prepare_target
        from rank import rank_target
        from score_grnade import GrnadeScorer, score_candidate, set_seeds
        cfg = load_config(str(VE / "config.yaml"))
        set_seeds(int(cfg["seed"]))
        scorer = GrnadeScorer(cfg)
    out = Path(a.out_dir)
    work = out / "engine_work"
    sets = {"ours": a.ours, **({"baseline": a.baseline} if a.baseline else {})}
    res = {"engine": "gRNAde validation engine", "checkpoint": Path(scorer.ckpt_path).name, "sets": {}}
    L = len(a.sequence)
    for key, folder in sets.items():
        with contextlib.redirect_stdout(io.StringIO()):
            rows = prepare_target(key, a.sequence, Path(folder), work / key / "clean", cfg)
            ok = [r for r in rows if r["status"] == "ok"]
            scores = [score_candidate(scorer, r, work / key / "scores") for r in ok]
            ranking = rank_target(scores, cfg, key)
        by_id = {r["candidate_id"]: r for r in rows}
        sc_by = {s["candidate_id"]: s for s in scores}
        cands = []
        for c in ranking["ranked"]:
            if c["rank"] is None:
                continue
            p = np.full(L, np.nan)
            sc = sc_by[c["candidate_id"]]
            rec = json.loads(Path(sc["cache_json"]).read_text(encoding="utf-8"))
            for ti, pt in zip(rec["target_index"], rec["p_true"]):
                if pt is not None and 0 <= ti < L:
                    p[ti] = pt
            src = by_id[c["candidate_id"]]["source_file"]
            cands.append({"rank": int(c["rank"]), "file": src, "perplexity": float(c["perplexity"]),
                          "zScore": float(c["z_score"]) if c["z_score"] not in (None, "") else 0.0,
                          "finalScore": float(c["final_score"]) if c["final_score"] not in (None, "") else 0.0,
                          "perNucleotide": [None if np.isnan(x) else round(float(x), 4) for x in p]})
        cands.sort(key=lambda c: c["rank"])
        if key == "ours":
            for c in cands:
                dst = out / f"model_{c['rank']}.pdb"
                write_pdb_with_bfactors(c["file"], dst, c["perNucleotide"], f"RANK {c['rank']} {Path(c['file']).name}")
                c["pdb"] = str(dst)
        res["sets"][key] = {"normalization": ranking["norm_method"], "confidence": ranking["confidence"],
                            "skipped": [{"file": r["source_file"], "reason": r["skip_reason"]} for r in rows if r["status"] != "ok"],
                            "candidates": cands}
    c = cfg["confidence"]
    res["thresholds"] = {"high": c.get("high_max_ppl"), "medium": c.get("medium_max_ppl")}
    emit(res)


def main():
    logging.disable(logging.WARNING)
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fold", "templates", "rnapro", "validate"):
        p = sub.add_parser(name)
        p.add_argument("--sequence", required=True)
        if name in ("rnapro", "validate"):
            p.add_argument("--out_dir", required=True)
        if name == "validate":
            p.add_argument("--ours", required=True)
            p.add_argument("--baseline")
    a = ap.parse_args()
    a.sequence = a.sequence.strip().upper().replace("T", "U")
    try:
        {"fold": cmd_fold, "templates": cmd_templates, "rnapro": cmd_rnapro, "validate": cmd_validate}[a.cmd](a)
    except Exception as e:                                   # the server shows the message and falls back
        emit({"error": f"{type(e).__name__}: {e}"})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
