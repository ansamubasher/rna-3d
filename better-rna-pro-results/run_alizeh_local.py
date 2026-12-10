"""
run_alizeh_local.py - run the validation engine + evaluation on the group's finished RNAPro test runs, on this PC (CPU).

Inputs (downloaded read-only from the group's Kaggle account):
    outputs/alizeh-rnapro-run-<tag>-test/cif_<tag>_test/<target>_sample_<k>_new.cif
        k = RNAPro template_idx (0..4 = templates top1, top1-2, ..., top1-5): the group's 5 predictions per RNA
    outputs/ve-rnapro-inputs/subset_all.csv, natives_c1.npz      (our inputs kernel: sequences, native C1')
    ../../tools/... and config.yaml                                (the engine, unchanged; only paths are overridden)

For each tag (john, selector):
    outputs/local-<tag>/models/<target>/<target>__t<k>_s0.cif      (same layout as our own RNAPro runs)
    -> src/prepare.py, src/score_grnade.py (N parallel CPU processes), src/rank.py
    -> ve_evaluate/ve_evaluate.py (US-align on C1', TM normalised by the native)
Results: outputs/local-<tag>/eval/summary.md, metrics.csv, paired_tests.csv, per_target.csv, bar_top1_best5.png

Usage (from validation_engine):  tools\venvs\rna\Scripts\python.exe kaggle\run_alizeh_local.py [--workers 8] [--tags john selector]
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

KG = Path(__file__).resolve().parent
VE = KG.parent
PY = sys.executable
INPUTS = KG / "outputs" / "ve-rnapro-inputs"
SPLITS = Path(os.environ.get("VE_SPLIT_IDS", str(VE / "tools" / "geometric-rna-design" / "data" / "split_ids")))


def run(cmd, log, env=None):
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"\n$ {' '.join(map(str, cmd))}\n")
        fh.flush()
        r = subprocess.run([str(c) for c in cmd], cwd=VE, stdout=fh, stderr=subprocess.STDOUT, env=env)
    if r.returncode:
        sys.exit(f"failed ({r.returncode}): {' '.join(map(str, cmd))} - see {log}")


def one(tag, workers):
    src = KG / "outputs" / f"alizeh-rnapro-run-{tag}-test" / f"cif_{tag}_test"
    out = KG / "outputs" / f"local-{tag}"
    models, ev = out / "models", out / "eval"
    for d in (models, ev, out / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    log = out / "logs" / "run.log"
    t0 = time.time()

    # ---- 1. lay out the group's cifs as models/<target>/<target>__t<k>_s0.cif
    seqs = dict(pd.read_csv(INPUTS / "subset_all.csv")[["target_id", "sequence"]].itertuples(index=False))
    n = 0
    for cif in sorted(src.glob("*_sample_*_new.cif")):
        tid, k = cif.name[:-len("_new.cif")].rsplit("_sample_", 1)
        if tid not in seqs:
            continue
        (models / tid).mkdir(exist_ok=True)
        dst = models / tid / f"{tid}__t{int(k)}_s0.cif"
        if not dst.exists():
            shutil.copy(cif, dst)
        n += 1
    targets = sorted(d.name for d in models.iterdir() if d.is_dir() and any(d.glob("*.cif")))
    pd.DataFrame({"target_id": targets, "sequence": [seqs[t] for t in targets],
                  "candidates_dir": [str(models / t) for t in targets]}).to_csv(out / "targets.csv", index=False)
    print(f"[{tag}] {len(targets)} RNAs, {n} RNAPro structures", flush=True)

    # ---- 2. engine config: the CASP15 config, only paths changed
    cfg = yaml.safe_load((VE / "config.yaml").read_text(encoding="utf-8"))
    cfg["data"]["processed_dir"] = str(out / "processed")
    cfg["data"]["manifest_csv"] = str(out / "manifest.csv")
    cfg["grnade"]["cache_dir"] = str(out / "grnade_cache")
    cfg["grnade"]["device"] = "cpu"
    cfg["output"]["results_dir"] = str(out)
    cfg["output"]["log_dir"] = str(out / "logs")
    cfg["output"]["plots_dir"] = str(out / "plots")
    # relative paths in config.yaml are resolved against the config file's folder: make them absolute
    def absolute(x):
        if isinstance(x, dict):
            return {k: absolute(v) for k, v in x.items()}
        if isinstance(x, list):
            return [absolute(v) for v in x]
        if isinstance(x, str) and x.startswith("tools/"):
            return str(VE / x)
        if isinstance(x, str) and x.startswith(("results/", "data/")):
            return str(out / x)                      # never touch the CASP15 data/results
        return x
    cfg = absolute(cfg)
    cp = out / "config_local.yaml"
    cp.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # ---- 3. engine: prepare -> score (parallel shards) -> rank
    run([PY, "src/prepare.py", "--config", cp, "--targets_csv", out / "targets.csv"], log)
    man = pd.read_csv(out / "manifest.csv")
    shards = out / "shards"
    shards.mkdir(exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    procs = []
    for i in range(workers):
        part = man.iloc[i::workers]
        if part.empty:
            continue
        part.to_csv(shards / f"manifest_{i}.csv", index=False)
        fh = open(out / "logs" / f"score_{i}.log", "w", encoding="utf-8")
        procs.append((subprocess.Popen([PY, "src/score_grnade.py", "--config", str(cp),
                                        "--manifest", str(shards / f"manifest_{i}.csv"),
                                        "--out_csv", str(shards / f"scores_{i}.csv")],
                                       cwd=VE, stdout=fh, stderr=subprocess.STDOUT, env=env), fh, i))
    for p, fh, i in procs:
        p.wait()
        fh.close()
        if p.returncode:
            sys.exit(f"[{tag}] scoring shard {i} failed - see {out / 'logs' / f'score_{i}.log'}")
    scores = pd.concat([pd.read_csv(shards / f"scores_{i}.csv") for _, _, i in procs], ignore_index=True)
    scores.to_csv(out / "grnade_scores.csv", index=False)
    run([PY, "src/rank.py", "--config", cp, "--scores", out / "grnade_scores.csv",
         "--out", out / "ranked_grnade.csv"], log)
    print(f"[{tag}] engine: {(scores.status == 'ok').sum()} of {len(scores)} scored ok, "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)

    # ---- 4. evaluation (input folder = ranked csv + models + native C1' + gRNAde split ids)
    evin = out / "eval_input"
    evin.mkdir(exist_ok=True)
    shutil.copy(out / "ranked_grnade.csv", evin / "ranked_grnade.csv")
    shutil.copy(INPUTS / "natives_c1.npz", evin / "natives_c1.npz")
    if SPLITS.is_dir():
        shutil.copytree(SPLITS, evin / "grnade_split_ids", dirs_exist_ok=True)
    if not (evin / "models").exists():
        shutil.copytree(models, evin / "models")
    env = dict(os.environ, VEV_INPUT=str(evin), VEV_WORK=str(ev), VEV_TEMP=str(out / "tmp"),
               VEV_USALIGN=str(VE / "tools" / "USalign" / "USalign.exe"), VEV_SKIP_PIP="1",
               VEV_TITLE=f"Validation engine on the group's RNAPro test run ({tag} templates)")
    run([PY, KG / "ve_evaluate" / "ve_evaluate.py"], log, env=env)
    print(f"[{tag}] done in {(time.time() - t0) / 60:.1f} min -> {ev / 'summary.md'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tags", nargs="+", default=["john", "selector"])
    a = ap.parse_args()
    for t in a.tags:
        one(t, a.workers)
