"""
ve_trust_run.py - Kaggle script (GPU): RNAPro on the 30-chain practice set, every template arm of
ve-trust-inputs (Steps 1 and 2 of RNAPro_template_improvement_plan.pdf), then scoring.

RNAPro setup and settings are the group's / ve-rnapro-run's, unchanged (commit 83a0b90, Private-Best-500M,
fp32, seed 42, 200 steps, 10 recycles, 1 sample per template set), with ONE code change:

    PATCH  rnapro/data/infer_data_pipeline.py, use_template == "ca_precomputed":
           template_coords_mask = 1 where the template has coordinates, 0 where it is NaN (the original sets
           all ones). Template slots that are entirely NaN are left out; if none is left, n_templates = 0 and the
           template embedder is skipped (RNAPro's own no-template path). For inputs without NaN (the john arm)
           the result is identical to the unpatched code.

Arms with n_templates_inf = 5 get all 5 template sets (t0 = top1 ... t4 = top1-5), others only t0.
Scoring: US-align (97325d3) on C1', TM normalised by the native, as the competition and ve-evaluate.

Outputs (/kaggle/working):
    models/<target>/<target>__t<k>_s0.cif + .json
    scores.csv           target, chain_id, arm, template_set, tm, ranking_score, plddt
    rnapro_trust.json    timing, failures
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
SUBSET = os.environ.get("VT_SUBSET", "all")        # "smoke": 2 chains x every arm, to test the setup
N_SAMPLE = 1
MAX_LEN = 512
CHUNK = 60
COMMIT = "83a0b90ae3ae1581ebedfe99301ea4e5965488ca"
HF_URL = "https://huggingface.co/nvidia/RNAPro-Private-Best-500M/resolve/main/rnapro-private-best-500m.ckpt"
CODE = TMP / "RNAPro"
EXTRA = ["ml_collections==1.1.0", "dm-tree==0.1.9", "biotite==1.4.0", "gemmi==0.6.7", "pdbeccdutils==0.8.6",
         "rdkit==2023.9.6", "modelcif==1.4", "optree==0.17.0", "icecream==2.1.7", "posix_ipc==1.3.0"]
MODELS = WORK / "models"
USALIGN_COMMIT = "97325d3aad852f8a4407649f25e697bbaa17e186"
BIN = TMP / "USalign" / "USalign"
RES3 = {"A": "  A", "C": "  C", "G": "  G", "U": "  U"}

PATCH_OLD_START = '        elif self.use_template == "ca_precomputed":'
PATCH_OLD_END = '        return data, atom_array, error_message'
PATCH_NEW = '''        elif self.use_template == "ca_precomputed":
            # VE PATCH: real coordinate mask (NaN = no template information), empty slots dropped
            template_combinations = [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3], [0, 1, 2, 3, 4]]
            xyz = np.asarray(self.template_features[data["sample_name"]]["xyz"], dtype=np.float32)  # [L, 5, 3]
            sel = [k for k in template_combinations[self.template_idx] if np.isfinite(xyz[:, k, 0]).any()]
            print(f"- VE patch: template set #{self.template_idx}, usable slots {sel}")
            if sel:
                t = torch.from_numpy(xyz[:, sel]).permute(1, 0, 2).float()
                m = torch.isfinite(t[..., 0]).float()
                data["input_feature_dict"]["template_coords"] = torch.nan_to_num(t, nan=0.0)
                data["input_feature_dict"]["template_coords_mask"] = m
                data["input_feature_dict"]["n_templates"] = torch.tensor([len(sel)])
            else:
                data["input_feature_dict"]["template_coords"] = torch.zeros(1, len(sequence), 3)
                data["input_feature_dict"]["template_coords_mask"] = torch.zeros(1, len(sequence))
                data["input_feature_dict"]["n_templates"] = torch.tensor([0])
'''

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
            continue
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
    """ve-rnapro-run setup(), plus the mask patch."""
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

    pf = CODE / "rnapro" / "data" / "infer_data_pipeline.py"
    src = pf.read_text()
    if "VE PATCH" not in src:
        a = src.index(PATCH_OLD_START)
        b = src.index(PATCH_OLD_END, a)
        pf.write_text(src[:a] + PATCH_NEW + src[b:])
    info["mask_patch"] = "VE PATCH" in pf.read_text()

    v = subprocess.run([sys.executable, "-c", "import torch,sys;print(torch.__version__, sys.version.split()[0])"],
                       capture_output=True, text=True).stdout.split()
    info["torch"], info["python"] = (v + ["?", "?"])[:2]
    info["gpu"] = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True,
                                 capture_output=True, text=True).stdout.strip()
    ckpt = TMP / "rnapro-private-best-500m.ckpt"
    if not ckpt.exists():
        sh(f"wget -q -O {ckpt} {HF_URL}")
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
    if not BIN.exists():
        sh(f"git clone -q https://github.com/pylelab/USalign.git {BIN.parent} && git -C {BIN.parent} checkout -q {USALIGN_COMMIT}"
           f" && g++ -O3 -ffast-math -o {BIN} {BIN.parent}/USalign.cpp -lm")
    info["setup_minutes"] = round((time.time() - t0) / 60, 1)
    return ckpt, rnet


def score(info, tg):
    import numpy as np
    import pandas as pd
    import biotite.structure.io.pdbx as pdbx
    nat = np.load(find("natives_c1.npz"))
    d = TMP / "score"
    d.mkdir(exist_ok=True)

    def write_pdb(path, seq, coords):
        lines, k = [], 0
        for i, (c, xyz) in enumerate(zip(seq, coords)):
            if not np.isfinite(xyz).all():
                continue
            k += 1
            lines.append(f"ATOM  {k:5d}  C1'{RES3.get(c, '  N')} A{i + 1:4d}    "
                         f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           C")
        Path(path).write_text("\n".join(lines) + "\nTER\nEND\n")

    def c1_of(cif, n):
        a = pdbx.get_structure(pdbx.CIFFile.read(str(cif)), model=1)
        a = a[a.chain_id == a.chain_id[0]]
        out = np.full((n, 3), np.nan)
        for r in sorted(set(a.res_id)):
            m = (a.res_id == r) & (a.atom_name == "C1'")
            if m.any() and 1 <= r <= n:
                out[r - 1] = a[m].coord[0]
        return out

    rows = []
    for _, t in tg.iterrows():
        n = t.length
        npdb = d / f"{t.chain_id}_native.pdb"
        if not npdb.exists():
            write_pdb(npdb, t.sequence, nat[f"c1_{t.chain_id}"])
        for k in range(t.n_templates_inf):
            cif = MODELS / t.target / f"{t.target}__t{k}_s0.cif"
            r = {"target": t.target, "chain_id": t.chain_id, "arm": t.arm, "template_set": k, "length": n,
                 "tm": np.nan, "ranking_score": np.nan, "plddt": np.nan}
            if cif.exists():
                ppdb = d / f"{t.target}_t{k}.pdb"
                write_pdb(ppdb, t.sequence, c1_of(cif, n))
                out = subprocess.run([str(BIN), str(ppdb), str(npdb), "-atom", " C1'", "-outfmt", "2"],
                                     capture_output=True, text=True).stdout.splitlines()
                lines = [l for l in out if l and not l.startswith("#")]
                r["tm"] = float(lines[0].split("\t")[3]) if lines else np.nan
                js = cif.with_suffix(".json")
                if js.exists():
                    j = json.loads(js.read_text())
                    r["ranking_score"] = j.get("ranking_score", np.nan)
                    r["plddt"] = j.get("plddt", np.nan)
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(WORK / "scores.csv", index=False)
    t0 = df[df.template_set == 0].groupby("arm").tm.agg(["mean", "count"]).round(4)
    info["prediction1_tm_by_arm"] = t0.to_dict(orient="index")
    info["missing_predictions"] = int(df.tm.isna().sum())
    print(t0, flush=True)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    info = {"subset": SUBSET, "n_sample": N_SAMPLE, "checkpoint": "RNAPro-Private-Best-500M"}
    ckpt, rnet = setup(info)
    print(json.dumps(info, indent=1), flush=True)

    import pandas as pd
    tg = pd.read_csv(find("targets.csv"))
    if SUBSET == "smoke":
        keep = tg.sort_values("length").chain_id.drop_duplicates().iloc[:2]
        tg = tg[tg.chain_id.isin(keep)]
    msa_dir = find(f"{tg.target.iloc[0]}.MSA.fasta").parent
    tpl = find("trust_templates.pt")
    base = TMP / "run_trust"
    base.mkdir(parents=True, exist_ok=True)
    wrapper = base / "ve_infer.py"
    wrapper.write_text(WRAPPER)

    n_gpu = max(1, len([l for l in info["gpu"].splitlines() if l.strip()]))
    info["gpus_used"] = n_gpu
    # batches: one n_templates_inf per batch; balance GPUs by predicted cost L^2 * n_sets
    jobs = []
    for nt, g in tg.groupby("n_templates_inf"):
        g = g.sort_values("length")
        for k in range(0, len(g), CHUNK):
            part = g.iloc[k:k + CHUNK]
            jobs.append((nt, part, float((part.length ** 2).sum() * nt)))
    jobs.sort(key=lambda j: -j[2])
    load, per_gpu = [0.0] * n_gpu, [[] for _ in range(n_gpu)]
    for j in jobs:
        g = load.index(min(load))
        per_gpu[g].append(j)
        load[g] += j[2]

    batches, lock = [], threading.Lock()
    t0 = time.time()

    def n_models(t):
        return len(list((MODELS / t).glob("*.cif"))) if (MODELS / t).exists() else 0

    def save():
        info["batches"] = batches
        info["elapsed_minutes"] = round((time.time() - t0) / 60, 1)
        (WORK / "rnapro_trust.json").write_text(json.dumps(info, indent=2, default=str))

    def run_batch(g, part, nt, name):
        run_dir = base / name
        run_dir.mkdir(parents=True, exist_ok=True)
        part.rename(columns={"target": "target_id"})[["target_id", "sequence"]].to_csv(run_dir / "sequences.csv", index=False)
        env = dict(os.environ, LAYERNORM_TYPE="torch", PYTHONPATH=str(CODE), CUDA_VISIBLE_DEVICES=str(g),
                   RNAPRO_DATA_ROOT_DIR=str(CODE / "release_data" / "ccd_cache"), VE_MODELS=str(MODELS))
        cmd = [sys.executable, str(wrapper),
               "--model_name", "rnapro_base", "--seeds", "42", "--dump_dir", "out",
               "--load_checkpoint_path", str(ckpt), "--dtype", "fp32",
               "--use_msa", "true", "--rna_msa_dir", str(msa_dir),
               "--use_template", "ca_precomputed", "--model.use_template", "ca_precomputed",
               "--template_data", str(tpl), "--template_idx", "0",
               "--model.use_RibonanzaNet2", "true", "--model.ribonanza_net_path", str(rnet),
               "--model.template_embedder.n_blocks", "2",
               "--model.N_cycle", "10", "--sample_diffusion.N_sample", str(N_SAMPLE), "--sample_diffusion.N_step", "200",
               "--load_strict", "true", "--num_workers", "0",
               "--triangle_attention", "torch", "--triangle_multiplicative", "torch",
               "--sequences_csv", str(run_dir / "sequences.csv"), "--max_len", str(MAX_LEN),
               "--logger", "print", "--n_templates_inf", str(nt)]
        tb = time.time()
        proc = subprocess.run(cmd, cwd=run_dir, env=env, capture_output=True, text=True)
        (WORK / f"inference_{name}.log").write_text(proc.stdout[-100000:] + "\n---- stderr ----\n" + proc.stderr[-50000:])
        with lock:
            batches.append({"gpu": g, "name": name, "n_templates_inf": nt, "targets": len(part),
                            "returncode": proc.returncode, "minutes": round((time.time() - tb) / 60, 1),
                            "incomplete": [t for t in part.target if n_models(t) < nt]})
            save()
        print(f"gpu {g} {name}: {len(part)} targets x {nt} sets, max length {part.length.max()}, "
              f"{(time.time() - tb) / 60:.1f} min, return code {proc.returncode}", flush=True)

    def worker(g):
        for i, (nt, part, _) in enumerate(per_gpu[g]):
            run_batch(g, part, nt, f"gpu{g}_b{i}_n{nt}")

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(n_gpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    info["inference_minutes"] = round((time.time() - t0) / 60, 1)
    save()
    score(info, tg)
    save()
    print(json.dumps({k: v for k, v in info.items() if k != "batches"}, indent=1, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
