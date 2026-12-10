"""
ve_validate.py - Kaggle script (GPU): the validation engine ranks RNAPro's candidates. This is the connection
between RNAPro and the engine.

For every RNA it takes the candidate pool written by ve-rnapro-run (models/<target>/*.cif) and runs the
engine's own batch pipeline, unchanged, from the code in the ansamubasher/ve-code dataset:
    src/prepare.py      --targets_csv   parse, map residues to the sequence, write clean PDBs (manifest)
    src/score_grnade.py --manifest      gRNAde teacher-forced perplexity per candidate (GPU)
    src/rank.py                         within-target z-score, rank, top-5, confidence
Then validate.py (the public entry point) is run on one RNA as a check that the single-RNA path agrees.

gRNAde: chaitjo/geometric-rna-design at 2453b18 (code), chaitjo/gRNAde at 91491fc7
(gRNAde_drop3d@0.75_maxlen@500.h5 + config.yaml), SHA-256 of the checkpoint checked against environment.md.
No training, no tuning: config.yaml is the CASP15 one; only paths and the device change.

Outputs (/kaggle/working):
    manifest.csv, grnade_scores.csv, ranked_grnade.csv      the engine's batch outputs
    submission_engine.csv     C1' of the engine's top 5 per RNA (competition format x_1..z_5)
    validate_check_<target>.json   validate.py output for one RNA
    ve_validate.json          versions, timing, counts
"""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/kaggle/temp")
VE = TMP / "validation_engine"
GRNADE_COMMIT = "2453b18778a1981ac25f314790e5395f1e9ab218"
HF_REPO, HF_REV = "chaitjo/gRNAde", "91491fc71584bf37fee8297781edf7df07b1d349"
CKPT = "gRNAde_drop3d@0.75_maxlen@500.h5"
CKPT_SHA256 = "d43454deaeec773644bfa52385b6fcc8264db256878fd9ca19ed8711ec62971c"


def sh(cmd, check=True, **kw):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check, **kw)


def find(name, required=True):
    hits = sorted(INPUT.rglob(name))
    if not hits and required:
        sys.exit(f"{name} not found under {INPUT}")
    return hits[0] if hits else None


def setup(info):
    t0 = time.time()
    TMP.mkdir(parents=True, exist_ok=True)
    src = find("validate.py").parent                                  # the ve-code dataset
    if not VE.exists():
        shutil.copytree(src, VE)
    tools = VE / "tools"
    repo = tools / "geometric-rna-design"
    if not repo.exists():
        sh(f"git clone -q https://github.com/chaitjo/geometric-rna-design.git {repo} && cd {repo} && git checkout -q {GRNADE_COMMIT}")

    # PyTorch Geometric for the torch that Kaggle ships (wheels first, source build as a fallback)
    import torch
    tv = torch.__version__.split("+")[0]
    cu = "cu" + torch.version.cuda.replace(".", "") if torch.version.cuda else "cpu"
    info["torch"], info["cuda"] = torch.__version__, torch.version.cuda
    sh(f"{sys.executable} -m pip install -q torch_geometric", check=False)
    r = sh(f"{sys.executable} -m pip install -q --only-binary=:all: torch_scatter torch_cluster "
           f"-f https://data.pyg.org/whl/torch-{tv}+{cu}.html", check=False)
    if r.returncode != 0:
        info["pyg_ops"] = "built from source"
        sh(f"{sys.executable} -m pip install -q --no-build-isolation torch_scatter torch_cluster")
    else:
        info["pyg_ops"] = f"wheels torch-{tv}+{cu}"
    sh(f"{sys.executable} -m pip install -q biotite==1.2.0 biopython cpdb-protein wandb python-dotenv einops "
       f"ml_collections pyyaml huggingface_hub", check=False)

    ck = repo / "checkpoints"
    ck.mkdir(exist_ok=True)
    from huggingface_hub import hf_hub_download
    for f in (CKPT, "config.yaml"):
        if not (ck / f).exists():
            shutil.copy(hf_hub_download(HF_REPO, f, revision=HF_REV), ck / f)
    digest = hashlib.sha256((ck / CKPT).read_bytes()).hexdigest()
    info["checkpoint_sha256_ok"] = digest == CKPT_SHA256
    if digest != CKPT_SHA256:
        sys.exit(f"checkpoint SHA-256 {digest} does not match {CKPT_SHA256}")
    info["gpu"] = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True,
                                 capture_output=True, text=True).stdout.strip()
    info["setup_minutes"] = round((time.time() - t0) / 60, 1)


def write_config(out):
    import yaml
    cfg = yaml.safe_load((VE / "config.yaml").read_text(encoding="utf-8"))
    cfg["data"]["processed_dir"] = str(out / "processed")
    cfg["data"]["manifest_csv"] = str(WORK / "manifest.csv")
    cfg["grnade"]["cache_dir"] = str(out / "grnade_cache")
    cfg["grnade"]["device"] = "auto"
    cfg["output"]["results_dir"] = str(WORK)
    cfg["output"]["log_dir"] = str(WORK / "logs")
    cfg["output"]["plots_dir"] = str(WORK / "plots")
    p = VE / "config_kaggle.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p, cfg


def c1_of(cif):
    """C1' of every residue of the first chain of a model, in order (gemmi-free: biotite)."""
    import biotite.structure.io.pdbx as pdbx
    import numpy as np
    a = pdbx.get_structure(pdbx.CIFFile.read(str(cif)), model=1)
    a = a[a.chain_id == a.chain_id[0]]
    return np.array([a[(a.res_id == r) & (a.atom_name == "C1'")].coord[0] if ((a.res_id == r) & (a.atom_name == "C1'")).any()
                     else [np.nan] * 3 for r in sorted(set(a.res_id))], dtype=float)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    info = {}
    setup(info)
    print(json.dumps(info, indent=1), flush=True)
    import pandas as pd
    import numpy as np

    out = TMP / "ve_out"
    out.mkdir(exist_ok=True)
    cfg_path, cfg = write_config(out)

    models = next(d for d in INPUT.rglob("models") if d.is_dir() and any(d.iterdir()))
    subset = sorted(INPUT.rglob("subset_*.csv"))
    seqs = {}
    for p in subset:
        seqs.update(dict(pd.read_csv(p)[["target_id", "sequence"]].itertuples(index=False)))
    targets = [d for d in sorted(models.iterdir()) if d.is_dir() and any(d.glob("*.cif")) and d.name in seqs]
    with open(out / "targets.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["target_id", "sequence", "candidates_dir"])
        for d in targets:
            w.writerow([d.name, seqs[d.name], str(d)])
    info["targets"] = len(targets)
    info["candidates"] = sum(len(list(d.glob("*.cif"))) for d in targets)
    print(f"{info['targets']} RNAs, {info['candidates']} candidate structures", flush=True)

    t0 = time.time()
    py = sys.executable
    sh(f"cd {VE} && {py} src/prepare.py --config {cfg_path} --targets_csv {out / 'targets.csv'}")
    sh(f"cd {VE} && {py} src/score_grnade.py --config {cfg_path} --manifest {WORK / 'manifest.csv'} "
       f"--out_csv {WORK / 'grnade_scores.csv'}")
    sh(f"cd {VE} && {py} src/rank.py --config {cfg_path} --scores {WORK / 'grnade_scores.csv'} "
       f"--out {WORK / 'ranked_grnade.csv'}")
    info["engine_minutes"] = round((time.time() - t0) / 60, 1)

    # ---- the engine's choice as a competition submission: C1' of its top 5 per RNA
    ranked = pd.read_csv(WORK / "ranked_grnade.csv")
    man = pd.read_csv(WORK / "manifest.csv")
    src_of = dict(zip(man.candidate_id, man.source_file)) if "source_file" in man else {}
    rows = []
    for tid, g in ranked.dropna(subset=["rank"]).sort_values("rank").groupby("target_id"):
        seq = seqs[tid]
        picks = []
        for cid in g.candidate_id.head(5):
            f = src_of.get(cid) or next((p for p in (models / tid).glob("*.cif") if p.stem == cid.split("#")[0]), None)
            if f is not None:
                f = Path(f) if Path(f).is_absolute() else VE / f
            c = c1_of(f) if f else np.zeros((len(seq), 3))
            if len(c) != len(seq):
                c = np.zeros((len(seq), 3))
            picks.append(np.nan_to_num(c))
        while picks and len(picks) < 5:
            picks.append(picks[-1])
        for r in range(len(seq)):
            d = {"ID": f"{tid}_{r + 1}", "resname": seq[r], "resid": r + 1}
            for m in range(5):
                d[f"x_{m + 1}"], d[f"y_{m + 1}"], d[f"z_{m + 1}"] = (float(v) for v in picks[m][r])
            rows.append(d)
    pd.DataFrame(rows).to_csv(WORK / "submission_engine.csv", index=False)

    # ---- the public entry point on one RNA, as a check
    t = targets[0]
    sh(f"cd {VE} && {py} validate.py --config {cfg_path} --sequence {seqs[t.name]} --candidates {t} "
       f"--target_id {t.name} --top_k 5 --out {WORK / f'validate_check_{t.name}.json'} --work_dir {out / 'validate_check'}",
       check=False)
    info["scored_ok"] = int((pd.read_csv(WORK / "grnade_scores.csv").status == "ok").sum())
    (WORK / "ve_validate.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
