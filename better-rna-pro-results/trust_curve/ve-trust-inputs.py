"""
ve_trust_inputs.py - Kaggle script (CPU): inputs for Steps 1 and 2 of the template-improvement plan
(RNAPro_template_improvement_plan.pdf).

Practice set: 30 chains from the VALIDATION split (never the test set), with a usable competition MSA and
length 20..200 (keeps one GPU run short). Templates come only from TRAIN chains released before the query.

Every (chain, arm) pair becomes one RNAPro "target" named <chain>-<arm>, with the same sequence and MSA, so one
RNAPro run covers all arms with the model loaded once.

Step 1 arms (trust curve; prediction 1 only):
    none        no template at all (RNAPro uses MSA + language model only)
    john        john's final five, john's adapter (global alignment, gaps filled with guesses) = group's runs
    native      the chain's own experimental C1' (unresolved residues left empty)
    nat80/60/40 native with smooth random distortion, scaled until template TM ~ 0.8 / 0.6 / 0.4
Step 2 arms (same john templates, only the copying changes; all 5 template sets):
    jmask       john's alignment, but gaps are LEFT EMPTY (masked) instead of filled with guesses
    jclean      secondary-structure-aware semi-global alignment (ViennaRNA), copy only well-aligned stretches,
                drop templates covering < MIN_COV of the chain
    jcleanord   jclean with the templates re-ordered by how much of the chain they cover well (prediction 1 only)

Template coordinates are stored with NaN = "no information"; the run script patches RNAPro so that NaN residues
get template_coords_mask = 0 (RNAPro's training already uses this mask; its inference code set it to all ones).
The john arm has no NaN, so it is fed exactly as in the group's runs.

Outputs (/kaggle/working):
    trust_templates.pt      {target: {"seq": str, "xyz": float32 [L, 5, 3] NaN = empty}}  (torch.save, like RNAPro)
    msa/<target>.MSA.fasta  one copy of the chain's MSA per target
    targets.csv             target, chain_id, arm, sequence, length, n_templates_inf
    natives_c1.npz          chain_ids, seq_<id>, c1_<id>
    template_quality.csv    chain_id, arm, slot, template, coverage, tm_template (US-align -TMscore 1, by native)
    trust_inputs.json       counts and checks
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path(os.environ.get("VI_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("VI_WORK", "/kaggle/working"))
TEMP = Path(os.environ.get("VI_TEMP", "/kaggle/temp"))
SEED, N_PRACTICE, LMIN, LMAX = 0, 30, 20, 200
MIN_COV = 0.4                     # jclean: drop templates that cover less of the chain than this
WIN, MIN_GOOD, MIN_ISLAND = 3, 0.6, 4
SS_W, SS_MATCH, SS_MISMATCH = 1.5, 1.0, -0.7
NOISE_TARGETS = {"nat80": 0.8, "nat60": 0.6, "nat40": 0.4}
ARMS_5 = ["john", "jmask", "jclean"]                       # all 5 template sets (prediction 1 = set 0)
ARMS_1 = ["none", "native", "nat80", "nat60", "nat40", "jcleanord"]
USALIGN_COMMIT = "97325d3aad852f8a4407649f25e697bbaa17e186"
BIN = Path(os.environ.get("VI_USALIGN", str(TEMP / "USalign" / "USalign")))
RES3 = {"A": "  A", "C": "  C", "G": "  G", "U": "  U"}

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load_base():
    """john's search and adapter, reused unchanged from ve-rnapro-inputs.py (same folder locally, input on Kaggle)."""
    if "adapt_template_to_query" in globals():          # bundled Kaggle script: base code is above
        return sys.modules[__name__]
    import importlib.util
    p = Path(__file__).resolve().parent / "ve_rnapro_inputs.py"
    if not p.exists():
        hits = sorted(INPUT.rglob("ve_rnapro_inputs.py")) + sorted(INPUT.rglob("ve-rnapro-inputs.py"))
        p = hits[0] if hits else None
    if p is None:
        sys.exit("ve_rnapro_inputs.py not found")
    spec = importlib.util.spec_from_file_location("vri", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# =============================================================================== US-align (template quality)
def build_usalign():
    if BIN.exists():
        return
    BIN.parent.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "-q", "https://github.com/pylelab/USalign.git", str(BIN.parent)], check=True)
    subprocess.run(["git", "-C", str(BIN.parent), "checkout", "-q", USALIGN_COMMIT], check=True)
    subprocess.run(["g++", "-O3", "-ffast-math", "-o", str(BIN), str(BIN.parent / "USalign.cpp"), "-lm"], check=True)


def write_pdb(path, seq, coords):
    lines, k = [], 0
    for i, (c, xyz) in enumerate(zip(seq, coords)):
        if not np.isfinite(xyz).all():
            continue
        k += 1
        lines.append(f"ATOM  {k:5d}  C1'{RES3.get(c, '  N')} A{i + 1:4d}    "
                     f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           C")
    Path(path).write_text("\n".join(lines) + "\nTER\nEND\n")
    return k


def tm_fixed(seq, coords, native, tag="x"):
    """TM-score of a template AS RNAPro RECEIVES IT: residue i of the template = residue i of the chain
    (US-align -TMscore 1), normalised by the native. Empty residues count as missing."""
    d = TEMP / "tm"
    d.mkdir(parents=True, exist_ok=True)
    a, b = d / f"{tag}_t.pdb", d / f"{tag}_n.pdb"
    if write_pdb(a, seq, coords) < 3 or write_pdb(b, seq, native) < 3:
        return 0.0
    out = subprocess.run([str(BIN), str(a), str(b), "-atom", " C1'", "-TMscore", "1", "-outfmt", "2"],
                         capture_output=True, text=True).stdout.splitlines()
    rows = [l for l in out if l and not l.startswith("#")]
    return float(rows[0].split("\t")[3]) if rows else 0.0


# =============================================================================== Step 2: cleaner copying
def dot_bracket(s):
    import RNA
    return RNA.fold(s)[0]


def ss_align(q, t, sq, st, match=2.9, mismatch=-1.0, gopen=-10.0, gext=-0.5):
    """Semi-global affine alignment (end gaps free) scoring sequence AND secondary-structure state.
    Returns list of (qi or None, ti or None) columns."""
    n, m = len(q), len(t)
    NEG = -1e18
    sub = np.where(np.array(list(q))[:, None] == np.array(list(t))[None, :], match, mismatch)
    sub = sub + SS_W * np.where(np.array(list(sq))[:, None] == np.array(list(st))[None, :], SS_MATCH, SS_MISMATCH)
    M = np.full((n + 1, m + 1), NEG)
    X = np.full((n + 1, m + 1), NEG)    # gap in template (query residue unaligned): moves i
    Y = np.full((n + 1, m + 1), NEG)    # gap in query: moves j
    M[0, :] = 0.0                        # free leading gaps on both sides
    M[:, 0] = 0.0
    for i in range(1, n + 1):
        row_prev_best = np.maximum(np.maximum(M[i - 1, :-1], X[i - 1, :-1]), Y[i - 1, :-1])
        M[i, 1:] = row_prev_best + sub[i - 1]
        X[i, 1:] = np.maximum(M[i - 1, 1:] + gopen, X[i - 1, 1:] + gext)
        Mi, Yi = M[i], Y[i]
        for j in range(1, m + 1):                                   # horizontal state is a running scan
            Yi[j] = max(Mi[j - 1] + gopen, Yi[j - 1] + gext)
    # free trailing gaps: best cell on last row or last column
    best = max(((n, j) for j in range(m + 1)), key=lambda c: max(M[c], X[c], Y[c]))
    best_c = max(((i, m) for i in range(n + 1)), key=lambda c: max(M[c], X[c], Y[c]))
    if max(M[best_c], X[best_c], Y[best_c]) > max(M[best], X[best], Y[best]):
        best = best_c
    i, j = best
    cols = [(k, None) for k in range(n - 1, i - 1, -1)] + [(None, k) for k in range(m - 1, j - 1, -1)]
    state = int(np.argmax([M[i, j], X[i, j], Y[i, j]]))
    while i > 0 and j > 0:
        if state == 0:
            cols.append((i - 1, j - 1))
            prev = [M[i - 1, j - 1], X[i - 1, j - 1], Y[i - 1, j - 1]]
            i, j = i - 1, j - 1
            state = int(np.argmax(prev))
        elif state == 1:
            cols.append((i - 1, None))
            state = 0 if np.isclose(X[i, j], M[i - 1, j] + gopen) else 1
            i -= 1
        else:
            cols.append((None, j - 1))
            state = 0 if np.isclose(Y[i, j], M[i, j - 1] + gopen) else 2
            j -= 1
    cols += [(k, None) for k in range(i - 1, -1, -1)] + [(None, k) for k in range(j - 1, -1, -1)]
    return cols[::-1]


def clean_copy(q, t, t_coords, sq, st):
    """Copy template C1' only on well-aligned stretches; everything else stays NaN (masked in RNAPro)."""
    cols = ss_align(q, t, sq, st)
    good = np.array([a is not None and b is not None and (q[a] == t[b] or (sq[a] == st[b] and sq[a] != "."))
                     for a, b in cols], dtype=float)
    out = np.full((len(q), 3), np.nan)
    keep = np.zeros(len(q), dtype=bool)
    for c, (a, b) in enumerate(cols):
        if a is None or b is None or not np.isfinite(t_coords[b]).all():
            continue
        lo, hi = max(0, c - WIN), min(len(cols), c + WIN + 1)
        if good[lo:hi].mean() >= MIN_GOOD:
            keep[a] = True
            out[a] = t_coords[b]
    # drop islands shorter than MIN_ISLAND consecutive chain positions
    i = 0
    while i < len(q):
        if keep[i]:
            j = i
            while j < len(q) and keep[j]:
                j += 1
            if j - i < MIN_ISLAND:
                keep[i:j] = False
                out[i:j] = np.nan
            i = j
        else:
            i += 1
    return out, float(keep.mean())


def masked_copy(q, t, t_coords, pairwise2, base):
    """john's alignment, no gap filling: unaligned / unresolved residues stay NaN."""
    aln = pairwise2.align.globalms(q, t, base.MATCH, base.MISMATCH, base.GAP_OPEN, base.GAP_EXT, one_alignment_only=True)[0]
    out = np.full((len(q), 3), np.nan)
    qi = ti = 0
    for a, b in zip(aln.seqA, aln.seqB):
        if a != "-" and b != "-":
            if ti < len(t_coords):
                out[qi] = t_coords[ti]
            qi += 1
            ti += 1
        elif a != "-":
            qi += 1
        elif b != "-":
            ti += 1
    return out


# =============================================================================== Step 1: degraded natives
def smooth_field(n, rng, sigma=3.0):
    x = rng.standard_normal((n, 3))
    k = np.exp(-0.5 * (np.arange(-3 * int(sigma), 3 * int(sigma) + 1) / sigma) ** 2)
    k /= k.sum()
    f = np.stack([np.convolve(x[:, d], k, mode="same") for d in range(3)], 1)
    return f / (np.sqrt((f ** 2).sum(1).mean()) + 1e-9)


def degrade(seq, native, target, rng, tag):
    """Native + scale * smooth random field; scale found by bisection so template TM ~ target."""
    field = smooth_field(len(seq), rng)
    lo, hi = 0.0, 40.0
    best = (9.0, native.copy(), 1.0)
    for _ in range(18):
        s = 0.5 * (lo + hi)
        c = native + s * field
        tm = tm_fixed(seq, c, native, tag)
        if abs(tm - target) < abs(best[0] - target):
            best = (tm, c, s)
        if abs(tm - target) < 0.01:
            break
        if tm > target:
            lo = s
        else:
            hi = s
    return best[1], best[0], best[2]


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    TEMP.mkdir(parents=True, exist_ok=True)
    base = load_base()
    base.pip("biopython==1.84", "ViennaRNA")
    from Bio import pairwise2
    from Bio.Align import PairwiseAligner
    import torch
    build_usalign()
    info = {"min_cov": MIN_COV, "win": WIN, "min_good": MIN_GOOD, "min_island": MIN_ISLAND, "ss_weight": SS_W}

    # ---- chains, split, dates (as ve-rnapro-inputs, but queries = VAL split)
    seq_raw = {}
    for ln in open(base.find("dataset.jsonl")):
        r = json.loads(ln)
        seq_raw[r["chain_id"]] = r["sequence"]
    meta = pd.read_csv(base.find("chain_list.tsv"), sep="\t")
    split = pd.read_csv(base.find("splits.tsv"), sep="\t")
    date = dict(zip(meta.chain_id, pd.to_datetime(meta.release_date, errors="coerce")))
    train = [c for c in split[split.split == "train"].chain_id if c in seq_raw]
    val = [c for c in split[split.split == "val"].chain_id if c in seq_raw]
    seq = {c: "".join(ch if ch in base.LETTERS else "A" for ch in seq_raw[c]) for c in train + val}
    info.update(train_chains=len(train), val_chains=len(val))

    # ---- MSAs (same rule as the group), practice set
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

    def msa_ok(p, s):
        rows = base.read_fasta(p)
        return bool(rows) and len({len(r) for r in rows}) == 1 and rows[0].replace("-", "").upper() == s

    ok = [c for c in val if LMIN <= len(seq[c]) <= LMAX and pd.notna(date.get(c))
          and msa_of(c) is not None and msa_ok(msa_of(c), seq[c])]
    info["val_with_msa_in_length_range"] = len(ok)

    # ---- C1' by position
    rmap = pd.read_csv(base.find("residue_map.tsv"), sep="\t", dtype={"chain_id": str, "cif_resname": str, "base": str},
                       keep_default_na=False, na_values=[""])
    rmap = {c: g for c, g in rmap.groupby("chain_id", sort=False)}
    ch_dir = next(d for d in INPUT.rglob("chains") if d.is_dir())

    def c1_by_position(cid):
        names, xyz = base.read_chain(ch_dir / f"{cid}.pdb")
        out = np.full((len(seq[cid]), 3), np.nan)
        g = rmap[cid]
        k = g.cif_res_index.to_numpy()
        okk = (k >= 0) & (k < len(names))
        pos = g.seq_pos.to_numpy()[okk] - 1
        c = xyz[k[okk], base.C1]
        good = ~np.isnan(c[:, 0]) & (pos >= 0) & (pos < len(out))
        out[pos[good]] = c[good]
        return out

    rng = np.random.default_rng(SEED)
    cand = list(rng.permutation(ok))
    coords = {c: c1_by_position(c) for c in train}
    practice = []
    for c in cand:                       # need >= 80% of residues resolved for a meaningful native template
        nat = c1_by_position(c)
        if np.isfinite(nat[:, 0]).mean() >= 0.8:
            coords[c] = nat
            practice.append(c)
        if len(practice) == N_PRACTICE:
            break
    info["practice"] = practice
    print(f"practice set: {len(practice)} val chains", flush=True)

    # ---- john's search for each practice chain (same scoring as ve-rnapro-inputs)
    al = PairwiseAligner()
    al.match_score, al.mismatch_score, al.open_gap_score, al.extend_gap_score = base.MATCH, base.MISMATCH, base.GAP_OPEN, base.GAP_EXT
    feats = {c: np.array(base.rna_features(seq[c])) for c in train + practice}
    kmers = {c: {seq[c][j:j + 3] for j in range(len(seq[c]) - 2)} for c in train + practice}
    tlen = np.array([len(seq[t]) for t in train])
    Ftr = np.array([feats[t] for t in train])
    Fn = Ftr / (np.linalg.norm(Ftr, axis=1, keepdims=True) + 1e-12)

    ss_cache = {}

    def ss(c):
        if c not in ss_cache:
            ss_cache[c] = dot_bracket(seq[c])
        return ss_cache[c]

    store, targets, quality, nat_out = {}, [], [], {}
    msa_dir = WORK / "msa"
    msa_dir.mkdir(exist_ok=True)
    for n_done, q in enumerate(practice):
        lq = len(seq[q])
        fq = feats[q] / (np.linalg.norm(feats[q]) + 1e-12)
        row = np.zeros(len(train), dtype=np.float32)
        allowed = np.array([pd.notna(date.get(t)) and date[t] < date[q] for t in train])
        for ti in np.nonzero(base.length_ok(lq, tlen))[0]:
            t = train[ti]
            al.mode = "global"
            g = al.score(seq[q], seq[t])
            al.mode = "local"
            loc = al.score(seq[q], seq[t])
            norm = 2.0 * min(lq, len(seq[t]))
            u = len(kmers[q] | kmers[t])
            comp = 0.4 * g / norm + 0.3 * loc / norm + 0.2 * float(fq @ Fn[ti]) + 0.1 * (len(kmers[q] & kmers[t]) / u if u else 0.0)
            row[ti] = max(comp, 0.0)
        picks = [train[i] for i in base.final_five(row, allowed, Ftr)]
        native = coords[q]
        nat_out[f"seq_{q}"] = np.array(seq_raw[q])
        nat_out[f"c1_{q}"] = native

        arms = {}
        # john plain (exactly the group's input)
        cs = [base.adapt_template_to_query(seq[q], seq[t], coords[t], pairwise2) for t in picks]
        if not cs:
            cs = [np.zeros((lq, 3))]
        while len(cs) < 5:
            cs.append(cs[-1].copy())
        arms["john"] = (cs, picks + [picks[-1] if picks else "none"] * (5 - len(picks)))
        # jmask
        cm = [masked_copy(seq[q], seq[t], coords[t], pairwise2, base) for t in picks]
        arms["jmask"] = (cm + [np.full((lq, 3), np.nan)] * (5 - len(cm)), picks + ["-"] * (5 - len(picks)))
        # jclean (+ coverage filter) and jcleanord
        cl = []
        for t in picks:
            xyz, cov = clean_copy(seq[q], seq[t], coords[t], ss(q), ss(t))
            cl.append((t, xyz, cov))
        kept = [x for x in cl if x[2] >= MIN_COV]
        pad = lambda lst: [x[1] for x in lst] + [np.full((lq, 3), np.nan)] * (5 - len(lst))
        names = lambda lst: [x[0] for x in lst] + ["-"] * (5 - len(lst))
        arms["jclean"] = (pad(kept), names(kept))
        kept_ord = sorted(kept, key=lambda x: -x[2])
        arms["jcleanord"] = (pad(kept_ord), names(kept_ord))
        # native-based and none
        empty = np.full((lq, 3), np.nan)
        arms["none"] = ([empty] * 5, ["-"] * 5)
        arms["native"] = ([native] + [empty] * 4, ["native"] + ["-"] * 4)
        for arm, tgt in NOISE_TARGETS.items():
            c, tm, s = degrade(seq[q], native, tgt, np.random.default_rng(SEED + n_done * 7 + int(tgt * 10)), f"{q}_{arm}")
            arms[arm] = ([c] + [empty] * 4, [f"native+noise{s:.2f}A"] + ["-"] * 4)

        for arm, (cs_arm, tnames) in arms.items():
            target = f"{q}-{arm}"
            store[target] = {"seq": seq[q], "xyz": np.stack(cs_arm, 1).astype(np.float32)}
            (msa_dir / f"{target}.MSA.fasta").write_text(msa_of(q).read_text())
            targets.append({"target": target, "chain_id": q, "arm": arm, "sequence": seq[q], "length": lq,
                            "n_templates_inf": 5 if arm in ARMS_5 else 1})
            for slot in range(5 if arm in ARMS_5 else 1):
                c = cs_arm[slot]
                quality.append({"chain_id": q, "arm": arm, "slot": slot, "template": tnames[slot],
                                "coverage": float(np.isfinite(c[:, 0]).mean()),
                                "tm_template": tm_fixed(seq[q], c, native, f"{q}_{arm}_{slot}") if np.isfinite(c).any() else 0.0})
        jt = [x["tm_template"] for x in quality if x["chain_id"] == q and x["slot"] == 0]
        print(f"  {n_done + 1}/{len(practice)} {q} L={lq} slot-0 template TM by arm: "
              + " ".join(f"{a}={v:.2f}" for a, v in zip(arms, jt)), flush=True)

    torch.save(store, WORK / "trust_templates.pt")
    pd.DataFrame(targets).to_csv(WORK / "targets.csv", index=False)
    qdf = pd.DataFrame(quality)
    qdf.to_csv(WORK / "template_quality.csv", index=False)
    np.savez_compressed(WORK / "natives_c1.npz", chain_ids=np.array(practice), **nat_out)
    t0 = qdf[qdf.slot == 0].groupby("arm").agg(tm_template=("tm_template", "mean"), coverage=("coverage", "mean"))
    info["template_tm_slot0_by_arm"] = t0.round(3).to_dict(orient="index")
    info["jclean_templates_kept_per_chain"] = (qdf[(qdf.arm == "jclean") & (qdf.template != "-")]
                                               .groupby("chain_id").size().reindex(practice, fill_value=0).describe().round(2).to_dict())
    info["targets"] = len(targets)
    info["predictions"] = int(sum(t["n_templates_inf"] for t in targets))
    (WORK / "trust_inputs.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
