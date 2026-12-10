"""
ve_rnapro_run.py - Kaggle script (GPU): RNAPro (frozen, Private-Best-500M) makes the candidate pool that the
validation engine ranks.

Setup and inference settings are the group's rnapro_run.py (template-finder/rnapro/), unchanged:
    code      NVIDIA-Digital-Bio/RNAPro at commit 83a0b90, pip install -e . --no-deps, plus pinned extras
    weights   nvidia/RNAPro-Private-Best-500M (Hugging Face)
    RNet2     shujun717/ribonanzanet2 (Kaggle model source)
    CCD       components.cif from wwPDB, RDKit cache for A, C, G, U only
    settings  fp32, torch triangle kernels, seed 42, 200 diffusion steps, 10 recycles,
              5 template combinations per chain (top1, top1-2, ..., top1-5), max length 512

Two additions for the validation engine (the only differences from the group's run):
    1. N_SAMPLE diffusion samples per template combination instead of 1, so each chain gets
       5 x N_SAMPLE candidate structures (a real pool to choose from).
    2. Every candidate is kept as a full-atom mmCIF WITH RNAPro's own confidence JSON
       (ranking_score, pLDDT, pTM). The group's script kept only sample 0 and dropped the JSON.
    If a batch runs out of GPU memory, its missing chains are re-run one at a time with N_SAMPLE = 1.

Candidate names: <target>__t<k>_s<r>.cif / .json
    k = template combination (0 = top1 ... 4 = top1-5), r = RNAPro's rank of the sample within that run
    (0 = highest ranking_score). t0_s0 is "RNAPro's prediction 1".

Outputs (/kaggle/working):
    models/<target>/<target>__t<k>_s<r>.cif + .json
    predictions_<tag>.csv      RNAPro's own submission (C1' of t0..t4, sample 0), as the group's runs
    rnapro_<tag>.json          timing, memory, packages, failures
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/kaggle/temp")
SUBSET = "all"                      # "smoke" (5 short chains) or "all" (every test chain with an MSA)
N_SAMPLE = 4                          # diffusion samples per template combination
TAG = f"ve_{SUBSET}"
TEMPLATES = "john_templates_plain.csv"
MAX_LEN = 512
CHUNK = 10
COMMIT = "83a0b90ae3ae1581ebedfe99301ea4e5965488ca"
HF_URL = "https://huggingface.co/nvidia/RNAPro-Private-Best-500M/resolve/main/rnapro-private-best-500m.ckpt"
CODE = TMP / "RNAPro"
EXTRA = ["ml_collections==1.1.0", "dm-tree==0.1.9", "biotite==1.4.0", "gemmi==0.6.7", "pdbeccdutils==0.8.6",
         "rdkit==2023.9.6", "modelcif==1.4", "optree==0.17.0", "icecream==2.1.7", "posix_ipc==1.3.0"]
MODELS = WORK / "models"

# Runs RNAPro's runner/inference.py with run_ptx wrapped so that every sample and its confidence JSON is kept.
WRAPPER = r'''
import glob, os, shutil, sys
sys.argv = ["inference.py"] + sys.argv[1:]
import runner.inference as inf
_orig = inf.run_ptx
def run_ptx(target_id, sequence, configs, solution, template_idx, runner):
    _orig(target_id, sequence, configs, solution, template_idx, runner)
    pred = f"{configs.dump_dir}/{target_id}/seed_42/predictions"
    out = os.path.join(os.environ["VE_MODELS"], target_id)
    os.makedirs(out, exist_ok=True)
    for p in glob.glob(f"{pred}/{target_id}_sample_*.cif"):
        r = p.rsplit("_sample_", 1)[1][:-4]
        if not r.isdigit():
            continue                                    # skip the _new.cif copy
        shutil.copy(p, f"{out}/{target_id}__t{template_idx}_s{r}.cif")
        j = f"{pred}/{target_id}_summary_confidence_sample_{r}.json"
        if os.path.exists(j):
            shutil.copy(j, f"{out}/{target_id}__t{template_idx}_s{r}.json")
inf.run_ptx = run_ptx
inf.run()
'''


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=True, **kw)


def find(name):
    hits = sorted(INPUT.rglob(name))
    if not hits:
        sys.exit(f"{name} not found under {INPUT}")
    return hits[0]


def setup(info):
    """Identical to the group's rnapro_run.py setup()."""
    t0 = time.time()
    TMP.mkdir(parents=True, exist_ok=True)
    if not CODE.exists():
        sh(f"git clone -q https://github.com/NVIDIA-Digital-Bio/RNAPro {CODE} && cd {CODE} && git checkout -q {COMMIT}")
    installed = {}
    for req in EXTRA:
        name = req.split("==")[0]
        r = subprocess.run(f"{sys.executable} -m pip install -q {req}", shell=True)
        if r.returncode != 0:
            subprocess.run(f"{sys.executable} -m pip install -q {name}", shell=True)
        v = subprocess.run(f"{sys.executable} -m pip show {name} | grep -i ^version", shell=True,
                           capture_output=True, text=True).stdout.strip().split(":")[-1].strip()
        installed[name] = v or "FAILED"
    info["packages"] = installed
    sh(f"{sys.executable} -m pip install -q --no-deps -e {CODE}")
    v = subprocess.run([sys.executable, "-c", "import torch,sys;print(torch.__version__, sys.version.split()[0])"],
                       capture_output=True, text=True).stdout.split()
    info["torch"], info["python"] = (v + ["?", "?"])[:2]
    info["gpu"] = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True,
                                 capture_output=True, text=True).stdout.strip()
    ckpt = TMP / "rnapro-private-best-500m.ckpt"
    if not ckpt.exists():
        sh(f"wget -q -O {ckpt} {HF_URL}")
    info["checkpoint_gb"] = round(ckpt.stat().st_size / 1e9, 2)
    rnet = TMP / "ribonanzanet2"
    if not rnet.exists():
        shutil.copytree(find("pairwise.yaml").parent, rnet)
    ccd = CODE / "release_data" / "ccd_cache"
    ccd.mkdir(parents=True, exist_ok=True)
    if not (ccd / "components.cif.rdkit_mol.pkl").exists():
        sh(f"cd {ccd} && wget -q https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz && gunzip -f components.cif.gz")
        sys.path.insert(0, str(CODE / "preprocess"))
        import pickle
        from gen_ccd_cache import _get_component_rdkit_mol_processing
        mols = {}
        for code in ["A", "C", "G", "U", "N", "DA", "DC", "DG", "DT"]:
            m = _get_component_rdkit_mol_processing((code, ccd / "components.cif"))
            if m is not None:
                mols[code] = m
        with open(ccd / "components.cif.rdkit_mol.pkl", "wb") as fh:
            pickle.dump(mols, fh)
        (ccd / "clusters-by-entity-40.txt").touch()
    info["setup_minutes"] = round((time.time() - t0) / 60, 1)
    return ckpt, rnet


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    info = {"subset": SUBSET, "templates": TEMPLATES, "tag": TAG, "n_sample": N_SAMPLE, "checkpoint": "RNAPro-Private-Best-500M"}
    ckpt, rnet = setup(info)
    print(json.dumps(info, indent=1), flush=True)

    import pandas as pd
    seqs = pd.read_csv(find(f"subset_{SUBSET}.csv"))[["target_id", "sequence"]]
    base = TMP / f"run_{TAG}"
    base.mkdir(parents=True, exist_ok=True)
    msa_dir = find(f"{seqs.target_id.iloc[0]}.MSA.fasta").parent
    sh(f"cd {base} && {sys.executable} {CODE}/preprocess/convert_templates_to_pt_files.py "
       f"--input_csv {find(TEMPLATES)} --output_name templates.pt")
    tpl = base / "release_data" / "kaggle" / "templates.pt"
    wrapper = base / "ve_infer.py"
    wrapper.write_text(WRAPPER)

    n_gpu = max(1, len([l for l in info["gpu"].splitlines() if l.strip()]))
    load, per_gpu = [0.0] * n_gpu, [[] for _ in range(n_gpu)]
    for _, r in seqs.assign(L=seqs.sequence.str.len()).sort_values("L", ascending=False).iterrows():
        g = load.index(min(load))
        per_gpu[g].append(r)
        load[g] += r.L ** 2
    info["gpus_used"] = n_gpu

    def cmd_for(run_dir, n_sample):
        return [sys.executable, str(wrapper),
                "--model_name", "rnapro_base", "--seeds", "42", "--dump_dir", "out",
                "--load_checkpoint_path", str(ckpt), "--dtype", "fp32",
                "--use_msa", "true", "--rna_msa_dir", str(msa_dir),
                "--use_template", "ca_precomputed", "--model.use_template", "ca_precomputed",
                "--template_data", str(tpl), "--template_idx", "0",
                "--model.use_RibonanzaNet2", "true", "--model.ribonanza_net_path", str(rnet),
                "--model.template_embedder.n_blocks", "2",
                "--model.N_cycle", "10", "--sample_diffusion.N_sample", str(n_sample), "--sample_diffusion.N_step", "200",
                "--load_strict", "true", "--num_workers", "0",
                "--triangle_attention", "torch", "--triangle_multiplicative", "torch",
                "--sequences_csv", str(run_dir / "sequences.csv"), "--max_len", str(MAX_LEN),
                "--logger", "print", "--n_templates_inf", "5"]

    batches, lock = [], threading.Lock()

    def n_models(cid):
        return len(list((MODELS / cid).glob("*.cif"))) if (MODELS / cid).exists() else 0

    def save():
        parts = [pd.read_csv(b["dir"] / "submission.csv") for b in batches if (b["dir"] / "submission.csv").exists()]
        if parts:
            pd.concat(parts).drop_duplicates("ID", keep="last").to_csv(WORK / f"predictions_{TAG}.csv", index=False)
        info["batches"] = [{k: v for k, v in b.items() if k != "dir"} for b in batches]
        info["models_per_chain"] = {c: n_models(c) for c in seqs.target_id}
        info["chains_with_no_models"] = [c for c, n in info["models_per_chain"].items() if n == 0]
        info["elapsed_minutes"] = round((time.time() - t0) / 60, 1)
        (WORK / f"rnapro_{TAG}.json").write_text(json.dumps(info, indent=2, default=str))

    def run_batch(g, part, name, n_sample):
        run_dir = base / name
        run_dir.mkdir(parents=True, exist_ok=True)
        part[["target_id", "sequence"]].to_csv(run_dir / "sequences.csv", index=False)
        env = dict(os.environ, LAYERNORM_TYPE="torch", PYTHONPATH=str(CODE), CUDA_VISIBLE_DEVICES=str(g),
                   RNAPRO_DATA_ROOT_DIR=str(CODE / "release_data" / "ccd_cache"), VE_MODELS=str(MODELS))
        tb = time.time()
        proc = subprocess.run(cmd_for(run_dir, n_sample), cwd=run_dir, env=env, capture_output=True, text=True)
        (WORK / f"inference_{TAG}_{name}.log").write_text(proc.stdout[-100000:] + "\n---- stderr ----\n" + proc.stderr[-50000:])
        with lock:
            batches.append({"dir": run_dir, "gpu": g, "name": name, "n_sample": n_sample,
                            "chains": part.target_id.tolist(), "lengths": part.sequence.str.len().tolist(),
                            "returncode": proc.returncode, "minutes": round((time.time() - tb) / 60, 1),
                            "incomplete": [c for c in part.target_id if n_models(c) < 5 * n_sample]})
            save()
        print(f"gpu {g} {name}: {len(part)} chains, max length {part.sequence.str.len().max()}, "
              f"{(time.time() - tb) / 60:.1f} min, return code {proc.returncode}", flush=True)

    def worker(g):
        rows = sorted(per_gpu[g], key=lambda r: r.L)
        for k in range(0, len(rows), CHUNK):
            part = pd.DataFrame(rows[k:k + CHUNK])
            run_batch(g, part, f"gpu{g}_batch{k // CHUNK}", N_SAMPLE)
            for _, r in part.iterrows():                       # fallback: out of memory -> one chain, 1 sample
                if n_models(r.target_id) < 5 * N_SAMPLE:
                    shutil.rmtree(MODELS / r.target_id, ignore_errors=True)
                    run_batch(g, pd.DataFrame([r]), f"gpu{g}_retry_{r.target_id}", 1)

    t0 = time.time()
    mem_log = open(WORK / f"gpu_memory_{TAG}.csv", "w")
    watcher = subprocess.Popen("nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -l 5",
                               shell=True, stdout=mem_log)
    threads = [threading.Thread(target=worker, args=(g,)) for g in range(n_gpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    watcher.terminate()
    mem_log.close()
    used = [int(l.split(",")[1].split()[0]) for l in (WORK / f"gpu_memory_{TAG}.csv").read_text().splitlines() if "," in l]
    info["peak_gpu_memory_mib"] = max(used) if used else None
    info["chains"] = int(len(seqs))
    info["inference_minutes"] = round((time.time() - t0) / 60, 1)
    save()
    print(json.dumps({k: v for k, v in info.items() if k not in ("batches", "models_per_chain")}, indent=1, default=str),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
