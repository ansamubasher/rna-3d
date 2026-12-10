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
# ---- bundled: john's search/adapter from ve-rnapro-inputs.py (unchanged) ----

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path(os.environ.get("VI_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("VI_WORK", "/kaggle/working"))
SEED, N_SMOKE = 0, 5
LETTERS = "ACGU"
MATCH, MISMATCH, GAP_OPEN, GAP_EXT = 2.9, -1.0, -10.0, -0.5
ATOMS = ["P", "C4'", "C1'", "C3'", "N"]
C1 = 2


def find(name, required=True):
    hits = sorted(INPUT.rglob(name))
    if not hits and required:
        sys.exit(f"{name} not found under {INPUT}")
    return hits[0] if hits else None


def pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)


# =============================================================================== structures (as build_features.py)
def read_chain(path):
    """Residues of one chain file in file order: (resnames, xyz [L,5,3] NaN = missing). Copied from build_features."""
    names, xyz = [], []
    key = None
    n1 = n9 = None
    for ln in open(path):
        rec = ln[:6]
        if rec == "ENDMDL":
            break
        if rec not in ("ATOM  ", "HETATM"):
            continue
        k = (ln[21], ln[22:27], ln[17:20])
        if k != key:
            if key is not None:
                xyz[-1][4] = n9 if n9 is not None else (n1 if n1 is not None else xyz[-1][4])
            key, n1, n9 = k, None, None
            names.append(ln[17:20].strip())
            xyz.append(np.full((5, 3), np.nan, dtype=np.float32))
        if ln[16] not in " A":
            continue
        atom = ln[12:16].strip()
        if atom in ("P", "C4'", "C1'", "C3'", "N1", "N9"):
            p = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            if atom == "N1":
                n1 = p
            elif atom == "N9":
                n9 = p
            else:
                xyz[-1][ATOMS.index(atom)] = p
    if key is not None:
        xyz[-1][4] = n9 if n9 is not None else (n1 if n1 is not None else xyz[-1][4])
    return names, np.array(xyz, dtype=np.float32).reshape(-1, 5, 3)


# =============================================================================== john's search (as john_search.py)
def repeat_content(s):
    if len(s) < 6:
        return 0.0
    n, count = len(s) - 3 + 1, 0
    for i in range(n):
        if s.find(s[i:i + 3], i + 3) != -1:
            count += 1
    return count / n


def rna_features(s):
    L = len(s)
    f = [s.count(x) / L for x in "AUGC"]
    for d in ("AU", "UA", "GC", "CG", "GU", "UG", "AA", "UU", "GG", "CC"):
        f.append(sum(1 for i in range(L - 1) if s[i:i + 2] == d) / (L - 1) if L > 1 else 0.0)
    a, u, g, c = f[0], f[1], f[2], f[3]
    f += [g + c, a + u, a + g, u + c, min(L / 1000.0, 1.0)]
    f.append(-sum(p * np.log2(p) for p in (a, u, g, c) if p > 0) / 2.0)
    f.append(repeat_content(s))
    return f


def length_ok(lq, lt):
    ratio = np.abs(lt - lq) / np.maximum(lt, lq)
    limit = np.where((lq < 50) | (lt < 50), 0.6, np.where((lq > 1000) | (lt > 1000), 0.2, 0.4))
    return ratio <= limit


def diversity_labels(F, k):
    n = len(F)
    if n <= k:
        return np.arange(n)
    chosen = [0]
    for _ in range(1, k):
        d = np.min(np.linalg.norm(F[:, None] - F[chosen][None], axis=-1), 1)
        d[chosen] = -1
        chosen.append(int(np.argmax(d)))
    lab = np.argmin(np.linalg.norm(F[:, None] - F[chosen][None], axis=-1), 1)
    lab[chosen] = np.arange(k)
    return lab


def final_five(score_row, allowed_row, feats, top_n=5):
    cand = np.nonzero((score_row > 0) & allowed_row)[0]
    cand = cand[np.argsort(-score_row[cand], kind="stable")]
    count = min(50, len(cand))
    if len(cand) > 10:
        thr = np.percentile(score_row[cand], 80)
        keep = cand[score_row[cand] >= thr]
        top = keep[:min(count, len(keep))]
    else:
        top = cand[:count]
    if len(top) <= top_n:
        return top[:top_n]
    F = feats[top]
    if len(top) >= 15:
        from sklearn.cluster import KMeans
        lab = KMeans(n_clusters=top_n, random_state=42, n_init=10).fit_predict(F)
    else:
        lab = diversity_labels(F, top_n)
    picks = [top[lab == c][0] for c in range(top_n) if (lab == c).any()]
    return np.array(sorted(picks, key=lambda t: -score_row[t])[:top_n])


def adapt_template_to_query(query_seq, template_seq, template_coords, pairwise2):
    """Copied from john's notebook via rnapro_inputs_test.py (template_coords [len(template_seq), 3], NaN = unresolved)."""
    aln = pairwise2.align.globalms(query_seq, template_seq, MATCH, MISMATCH, GAP_OPEN, GAP_EXT, one_alignment_only=True)[0]
    aq, at = aln.seqA, aln.seqB
    q = np.full((len(query_seq), 3), np.nan)
    qi = ti = 0
    for a, b in zip(aq, at):
        if a != "-" and b != "-":
            if ti < len(template_coords):
                q[qi] = template_coords[ti]
            ti += 1
            qi += 1
        elif a != "-":
            qi += 1
        elif b != "-":
            ti += 1
    bb = 5.9
    for i in range(len(q)):
        if np.isnan(q[i, 0]):
            prev_v = next((j for j in range(i - 1, -1, -1) if not np.isnan(q[j, 0])), None)
            next_v = next((j for j in range(i + 1, len(q)) if not np.isnan(q[j, 0])), None)
            if prev_v is not None and next_v is not None:
                gap = next_v - prev_v
                total = np.linalg.norm(q[next_v] - q[prev_v])
                expected = gap * bb
                if total < expected * 0.7:
                    direction = (q[next_v] - q[prev_v]) / (np.linalg.norm(q[next_v] - q[prev_v]) + 1e-10)
                    for k, idx in enumerate(range(prev_v + 1, next_v)):
                        prog = (k + 1) / gap
                        base = q[prev_v] + direction * expected * prog
                        perp = np.cross(direction, [0, 0, 1])
                        if np.linalg.norm(perp) < 1e-6:
                            perp = np.cross(direction, [1, 0, 0])
                        perp = perp / (np.linalg.norm(perp) + 1e-10)
                        q[idx] = base + perp * 2.0 * np.sin(prog * np.pi)
                else:
                    for k, idx in enumerate(range(prev_v + 1, next_v)):
                        w = (k + 1) / gap
                        q[idx] = (1 - w) * q[prev_v] + w * q[next_v]
            elif prev_v is not None:
                if prev_v > 0 and not np.isnan(q[prev_v - 1, 0]):
                    direction = (q[prev_v] - q[prev_v - 1]) / (np.linalg.norm(q[prev_v] - q[prev_v - 1]) + 1e-10)
                else:
                    direction = np.array([1.0, 0.0, 0.0])
                for step in range(1, i - prev_v + 1):
                    if prev_v + step < len(q):
                        q[prev_v + step] = q[prev_v] + direction * bb * step
            elif next_v is not None:
                direction = np.array([-1.0, 0.0, 0.0])
                for step in range(next_v - i, 0, -1):
                    if next_v - step >= 0:
                        q[next_v - step] = q[next_v] - direction * bb * step
    return np.nan_to_num(q)


def read_fasta(p, only_first=False):
    seqs, cur = [], []
    with open(p) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                    if only_first:
                        return seqs
                cur = []
            elif line:
                cur.append(line)
    if cur:
        seqs.append("".join(cur))
    return seqs


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    pip("biopython==1.84")
    from Bio import pairwise2
    from Bio.Align import PairwiseAligner
    info = {}

    # ---- chains, sequences, split, dates
    seq_raw = {}
    for ln in open(find("dataset.jsonl")):
        r = json.loads(ln)
        seq_raw[r["chain_id"]] = r["sequence"]
    meta = pd.read_csv(find("chain_list.tsv"), sep="\t")
    split = pd.read_csv(find("splits.tsv"), sep="\t")
    date = dict(zip(meta.chain_id, pd.to_datetime(meta.release_date, errors="coerce")))
    train = [c for c in split[split.split == "train"].chain_id if c in seq_raw]
    test = [c for c in split[split.split == "test"].chain_id if c in seq_raw]
    seq = {c: "".join(ch if ch in LETTERS else "A" for ch in seq_raw[c]) for c in train + test}   # as features.npz
    info.update(train_chains=len(train), test_chains=len(test))
    print(f"{len(train)} train chains (templates), {len(test)} test chains (queries)", flush=True)

    # ---- C1' by sequence position (as build_features.py + rnapro_inputs c1_by_position)
    rmap = pd.read_csv(find("residue_map.tsv"), sep="\t", dtype={"chain_id": str, "cif_resname": str, "base": str},
                       keep_default_na=False, na_values=[""])
    rmap = {c: g for c, g in rmap.groupby("chain_id", sort=False)}
    ch_dir = next(d for d in INPUT.rglob("chains") if d.is_dir())
    mism = {"resname": 0, "compared": 0}

    def c1_by_position(cid):
        names, xyz = read_chain(ch_dir / f"{cid}.pdb")
        L = len(names)
        out = np.full((len(seq[cid]), 3), np.nan)
        g = rmap[cid]
        k = g.cif_res_index.to_numpy()
        ok = (k >= 0) & (k < L)
        pos = g.seq_pos.to_numpy()[ok] - 1
        c = xyz[k[ok], C1]
        mism["compared"] += int(ok.sum())
        mism["resname"] += int(sum(a != b for a, b in zip(np.array(names, dtype=object)[k[ok]], g.cif_resname.to_numpy()[ok])))
        good = ~np.isnan(c[:, 0]) & (pos >= 0) & (pos < len(out))
        out[pos[good]] = c[good]
        return out

    coords = {}
    for c in train + test:
        coords[c] = c1_by_position(c)
    info["residue_name_mismatches"] = mism
    print(f"C1' read for {len(coords)} chains; residue-name mismatches {mism}", flush=True)

    # ---- john's composite score, test queries x train templates
    al = PairwiseAligner()
    al.match_score, al.mismatch_score, al.open_gap_score, al.extend_gap_score = MATCH, MISMATCH, GAP_OPEN, GAP_EXT
    feats = {c: np.array(rna_features(seq[c])) for c in train + test}
    kmers = {c: {seq[c][j:j + 3] for j in range(len(seq[c]) - 2)} for c in train + test}
    tlen = np.array([len(seq[t]) for t in train])
    Ftr = np.array([feats[t] for t in train])
    Fn = Ftr / (np.linalg.norm(Ftr, axis=1, keepdims=True) + 1e-12)
    S = np.zeros((len(test), len(train)), dtype=np.float32)
    before = np.zeros_like(S, dtype=bool)
    for qi, q in enumerate(test):
        lq = len(seq[q])
        fq = feats[q] / (np.linalg.norm(feats[q]) + 1e-12)
        before[qi] = [pd.notna(date.get(t)) and pd.notna(date.get(q)) and date[t] < date[q] for t in train]
        for ti in np.nonzero(length_ok(lq, tlen))[0]:
            t = train[ti]
            al.mode = "global"
            g = al.score(seq[q], seq[t])
            al.mode = "local"
            loc = al.score(seq[q], seq[t])
            norm = 2.0 * min(lq, len(seq[t]))
            u = len(kmers[q] | kmers[t])
            comp = 0.4 * g / norm + 0.3 * loc / norm + 0.2 * float(fq @ Fn[ti]) + 0.1 * (len(kmers[q] & kmers[t]) / u if u else 0.0)
            S[qi, ti] = max(comp, 0.0)
        if (qi + 1) % 25 == 0:
            print(f"  scored {qi + 1}/{len(test)} queries", flush=True)

    # ---- MSAs (same rule as the group)
    dirs = {d.name: d for d in INPUT.rglob("MSA*") if d.is_dir()}
    order = [dirs[k] for k in ("MSA_v2", "MSA") if k in dirs]
    by_seq = {}
    for d in order:
        for p in sorted(d.glob("*.fasta")):
            first = read_fasta(p, only_first=True)
            if first:
                by_seq.setdefault(first[0].replace("-", "").upper(), p)

    def msa_of(c):
        for d in order:
            p = d / f"{c}.MSA.fasta"
            if p.exists():
                return p
        return by_seq.get(seq[c])

    def msa_ok(p, s):
        rows = read_fasta(p)
        return bool(rows) and len({len(r) for r in rows}) == 1 and rows[0].replace("-", "").upper() == s

    has = [i for i, c in enumerate(test) if msa_of(c) is not None and msa_ok(msa_of(c), seq[c])]
    chosen = list(np.random.default_rng(SEED).permutation(has))
    info.update(with_usable_msa=len(has), msa_dirs=[d.name for d in order])
    print(f"{len(test)} test chains, {len(has)} with a usable MSA", flush=True)

    # ---- templates (plain: alignment only), natives, logs
    msa_dir = WORK / "msa"
    msa_dir.mkdir(exist_ok=True)
    rows, log, nat = [], [], {}
    for qi in chosen:
        q = test[qi]
        (msa_dir / f"{q}.MSA.fasta").write_text(msa_of(q).read_text())
        picks = final_five(S[qi], before[qi], Ftr)
        cs = []
        for rank, ti in enumerate(picks):
            cs.append(adapt_template_to_query(seq[q], seq[train[ti]], coords[train[ti]], pairwise2))
            log.append({"target_id": q, "rank": rank + 1, "template": train[ti], "john_score": float(S[qi, ti])})
        if not cs:                                               # no dated template: RNAPro still needs 5 entries
            cs = [np.zeros((len(seq[q]), 3))]
            log.append({"target_id": q, "rank": 0, "template": "none", "john_score": 0.0})
        while len(cs) < 5:
            cs.append(cs[-1].copy())
        for r in range(len(seq[q])):
            d = {"ID": f"{q}_{r + 1}", "resname": seq[q][r], "resid": r + 1}
            for m in range(5):
                d[f"x_{m + 1}"], d[f"y_{m + 1}"], d[f"z_{m + 1}"] = (float(v) for v in cs[m][r])
            rows.append(d)
        nat[f"seq_{q}"] = np.array(seq_raw[q])
        nat[f"c1_{q}"] = coords[q]

    pd.DataFrame(rows).to_csv(WORK / "john_templates_plain.csv", index=False)
    log = pd.DataFrame(log)
    log.to_csv(WORK / "chosen_templates.csv", index=False)
    ids = [test[i] for i in chosen]
    np.savez_compressed(WORK / "natives_c1.npz", chain_ids=np.array(ids), **nat)
    sub = pd.DataFrame({"target_id": ids, "sequence": [seq[c] for c in ids]})
    sub["length"] = sub.sequence.str.len()
    sub.to_csv(WORK / "subset_all.csv", index=False)
    smoke = sub.sort_values("length").iloc[:N_SMOKE]
    smoke.to_csv(WORK / "subset_smoke.csv", index=False)
    info.update(subset=len(sub), smoke=smoke.target_id.tolist(), smoke_lengths=smoke.length.tolist(),
                length_min_median_max=[int(sub.length.min()), int(sub.length.median()), int(sub.length.max())],
                chains_with_fewer_than_5_templates=int((log[log["rank"] > 0].groupby("target_id").size() < 5).sum()),
                chains_with_no_template=int((log["rank"] == 0).sum()), date_filter=True, templates="john final five, plain")
    (WORK / "ve_inputs.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info, indent=2, default=str), flush=True)
    return 0



# ---- trust-curve code ----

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
