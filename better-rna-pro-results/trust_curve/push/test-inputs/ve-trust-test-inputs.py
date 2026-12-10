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



# ---- from ve-trust-inputs.py ----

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



# ---- test main ----

import io

LISTS = {"jc": "target_id,rank,template,john_score,tm_to_query,template_len\n8FCS_A,1,2VPL_D,0.5524836182594299,0.26868999004364014,48\n8FCS_A,2,5CZZ_B,0.5149663090705872,0.3705599904060364,73\n8FCS_A,3,5UZZ_A,0.5111046433448792,0.2865599989891052,31\n8FCS_A,4,4AOB_A,0.5076753497123718,0.23535999655723572,94\n8FCS_A,5,2KRL_A,0.47828343510627747,0.2576499879360199,102\n7PWG_3,1,6ZJ3_LO,0.8815433979034424,0.8997200131416321,120\n7PWG_3,2,6AZ3_8,0.7868579030036926,0.9225000143051147,118\n7PWG_3,3,5XY3_3,0.6603285670280457,0.9454100131988525,118\n7PWG_3,4,4V6U_B3,0.6489031314849854,0.7902399897575378,126\n7PWG_3,5,4V4W_B9,0.6146226525306702,0.5044500231742859,108\n4QI2_E,1,1HVU_F,0.6353164911270142,0.20389999449253082,30\n4QI2_E,2,1ULL_A,0.4591909945011139,0.16432000696659088,35\n4QI2_E,3,1NC0_A,0.4380275309085846,0.2234099954366684,24\n4QI2_E,4,2M22_A,0.43669477105140686,0.20592999458312988,23\n4QI2_E,5,2GIP_A,0.4364432692527771,0.3497300148010254,28\n4L8H_R,1,1XOK_A,0.6026772260665894,0.241349995136261,30\n4L8H_R,2,1G1X_J,0.49707287549972534,0.20670999586582184,44\n4L8H_R,3,4FNJ_A,0.4868471324443817,0.31123998761177063,35\n4L8H_R,4,2FY1_B,0.45655110478401184,0.30570000410079956,21\n4L8H_R,5,2QH3_A,0.39116209745407104,0.20056000351905823,23\n8TPU_AC,1,6FT6_2,0.7498617768287659,0.8281599879264832,162\n8TPU_AC,2,8JIV_Ac,0.6655272245407104,0.812749981880188,158\n8TPU_AC,3,6XU7_A8,0.6288355588912964,0.6981499791145325,123\n8TPU_AC,4,8APN_A3,0.4794468581676483,0.2299399971961975,207\n8TPU_AC,5,7F0D_B,0.47563886642456055,0.18911999464035034,115\n6GB2_BB,1,4YYE_C,0.5770859122276306,0.501039981842041,76\n6GB2_BB,2,5KCS_1x,0.5554997324943542,0.3831300139427185,77\n6GB2_BB,3,5MRE_bb,0.5414046049118042,0.4215700030326843,76\n6GB2_BB,4,5DCV_D,0.4778062403202057,0.20760999619960785,51\n6GB2_BB,5,5VW1_C,0.4699813425540924,0.18669000267982483,85\n3B4A_B,1,2NZ4_Q,0.5805286169052124,0.6774299740791321,141\n3B4A_B,2,1U9S_A,0.4777750074863434,0.24627000093460083,161\n3B4A_B,3,1S9S_A,0.4776291847229004,0.1945199966430664,101\n3B4A_B,4,2IHX_B,0.47424599528312683,0.18657000362873077,75\n3B4A_B,5,2GIS_A,0.4607955813407898,0.24446000158786774,94\n8ZDR_A,1,8X5V_B,0.5820350646972656,0.25418999791145325,110\n8ZDR_A,2,6IFO_D,0.571178138256073,0.26245999336242676,99\n8ZDR_A,3,2QBZ_X,0.4981183409690857,0.20330999791622162,161\n8ZDR_A,4,8WMM_O,0.49605798721313477,0.3955099880695343,127\n8ZDR_A,5,7PKT_5,0.47933799028396606,0.24875999987125397,149\n6ZP4_1,1,5OA3_1,0.9478843808174133,0.6572999954223633,75\n6ZP4_1,2,6R6G_2,0.8529285788536072,0.6555200219154358,75\n6ZP4_1,3,3AMT_B,0.7503002285957336,0.6359599828720093,78\n6ZP4_1,4,4WC3_B,0.7177867889404297,0.5182700157165527,76\n6ZP4_1,5,3OUY_C,0.6065484881401062,0.27344000339508057,35\n8FRU_3,1,6ZJ3_LO,0.8751635551452637,0.8931499719619751,120\n8FRU_3,2,6AZ3_8,0.7907518148422241,0.9178900122642517,118\n8FRU_3,3,4V6X_A7,0.7577376961708069,0.8952400088310242,121\n8FRU_3,4,5XY3_3,0.6636559367179871,0.9449399709701538,118\n8FRU_3,5,4V6U_B3,0.6486139893531799,0.7882300019264221,126\n3FU2_C,1,1RNK_A,0.4777797758579254,0.1817999929189682,34\n3FU2_C,2,1HVU_F,0.47013014554977417,0.14260999858379364,30\n3FU2_C,3,1KPY_A,0.46962374448776245,0.20081999897956848,33\n3FU2_C,4,1TOB_A,0.4463363587856293,0.21356000006198883,27\n3FU2_C,5,1IKD_A,0.41698384284973145,0.16850000619888306,22\n8BRM_LE,1,6ZJ3_LO,0.8422530889511108,0.9353600144386292,120\n8BRM_LE,2,6AZ3_8,0.7817469239234924,0.9437400102615356,118\n8BRM_LE,3,5XY3_3,0.6760318279266357,0.9391099810600281,118\n8BRM_LE,4,4V6U_B3,0.6555572152137756,0.8160799741744995,126\n8BRM_LE,5,4V4W_B9,0.6184022426605225,0.49990999698638916,108\n8JIV_Ab,1,7QEP_2,0.8543306589126587,0.9221900105476379,119\n8JIV_Ab,2,6XU7_A7,0.822655975818634,0.9389100074768066,120\n8JIV_Ab,3,8P60_K70,0.781343400478363,0.919189989566803,119\n8JIV_Ab,4,5XY3_3,0.6568822860717773,0.9033100008964539,118\n8JIV_Ab,5,4V7Z_DB,0.568609356880188,0.7142400145530701,122\n4Q9R_R,1,4BY9_B,0.5462024807929993,0.15094999969005585,72\n4Q9R_R,2,2HW8_B,0.5383723974227905,0.24129000306129456,36\n4Q9R_R,3,3LA5_A,0.49633240699768066,0.27070000767707825,71\n4Q9R_R,4,1U0B_A,0.487491250038147,0.27292001247406006,74\n4Q9R_R,5,2L1F_A,0.4775692820549011,0.2461100071668625,65\n1TJZ_A,1,1F9L_A,0.7325969338417053,0.16288000345230103,22\n1TJZ_A,2,1NC0_A,0.6235089302062988,0.1166900023818016,24\n1TJZ_A,3,1HMH_E,0.6146065592765808,0.18276000022888184,34\n1TJZ_A,4,1BVJ_A,0.6142196655273438,0.22306999564170837,23\n1TJZ_A,5,1JP0_A,0.5332785248756409,0.1418599933385849,21\n6K0B_Y,1,4UE5_A,0.49887576699256897,0.20353999733924866,299\n6K0B_Y,2,5U4J_a,0.4906423091888428,0.19272999465465546,299\n6K0B_Y,3,3DIR_A,0.4857947528362274,0.1843699961900711,174\n6K0B_Y,4,5J02_A,0.475181519985199,0.21491999924182892,418\n6K0B_Y,5,4GMA_Z,0.47398313879966736,0.1703300029039383,210\n9DTR_I,1,6BK8_i,0.6366058588027954,0.5937600135803223,59\n9DTR_I,2,1Y26_X,0.5801625847816467,0.1720699965953827,71\n9DTR_I,3,2KUW_A,0.544826090335846,0.198730006814003,48\n9DTR_I,4,4PLX_C,0.5249109268188477,0.18376000225543976,76\n9DTR_I,5,6T0U_V,0.5083045363426208,0.0914900004863739,23\n1A9N_Q,1,1IKD_A,0.4466869831085205,0.15564000606536865,22\n1A9N_Q,2,1ULL_A,0.44115057587623596,0.2041199952363968,35\n1A9N_Q,3,1A51_A,0.393819659948349,0.1712000072002411,41\n1A9N_Q,4,1HMH_E,0.3666994869709015,0.25301000475883484,34\n1A9N_Q,5,361D_A,0.36515212059020996,0.2688100039958954,20\n5JEA_R,1,4V4Y_A1,0.627360463142395,0.08157999813556671,50\n5JEA_R,2,3P22_E,0.5037777423858643,0.2030400037765503,40\n5JEA_R,3,2RO2_A,0.4462878704071045,0.15330000221729279,23\n5JEA_R,4,2KUW_A,0.3919743001461029,0.18059000372886658,48\n5JEA_R,5,4TUX_C,0.3707575500011444,0.12841999530792236,26\n7UCJ_2,1,7ASE_1,1.037056803703308,0.6786100268363953,75\n7UCJ_2,2,5OA3_1,0.9430968165397644,0.61913001537323,75\n7UCJ_2,3,3J81_1,0.9069237112998962,0.4913899898529053,75\n7UCJ_2,4,4WC3_B,0.6844972372055054,0.5508800148963928,76\n7UCJ_2,5,3OUY_C,0.6208814978599548,0.31672000885009766,35\n4WJ3_Q,1,3KFU_M,0.9877675771713257,0.6543899774551392,76\n4WJ3_Q,2,1FIR_A,0.9543803930282593,0.47192999720573425,76\n4WJ3_Q,3,1C0A_B,0.8012905716896057,0.5272499918937683,77\n4WJ3_Q,4,486D_A,0.7275028228759766,0.482589989900589,74\n4WJ3_Q,5,1JGP_D,0.6950104236602783,0.504859983921051,74\n7QR4_B,1,1VC5_B,0.6545618176460266,0.3857100009918213,76\n7QR4_B,2,6SDY_B,0.6083505153656006,0.1976500004529953,34\n7QR4_B,3,5FJ4_D,0.5945051908493042,0.28481000661849976,35\n7QR4_B,4,6XJZ_A,0.5406923294067383,0.23609000444412231,58\n7QR4_B,5,3AM1_B,0.4846363663673401,0.24205000698566437,81\n6KYV_G,1,2HEM_A,0.8139564394950867,0.17844000458717346,24\n6KYV_G,2,1M82_A,0.6912032961845398,0.3284200131893158,25\n6KYV_G,3,1JO7_A,0.6465484499931335,0.2606000006198883,31\n6KYV_G,4,6SDY_B,0.6228932738304138,0.27285000681877136,34\n6KYV_G,5,1B36_A,0.5970880389213562,0.23597000539302826,38\n7NWW_z,1,4V8F_BB,0.7258299589157104,0.662850022315979,85\n7NWW_z,2,4V9I_CY,0.7121062278747559,0.5391499996185303,75\n7NWW_z,3,4WC3_B,0.6973544955253601,0.48611000180244446,76\n7NWW_z,4,3Q1Q_C,0.6660019159317017,0.5601099729537964,86\n7NWW_z,5,1WZ2_D,0.6431601047515869,0.6238499879837036,88\n1K6H_A,1,1FMN_A,0.8218995928764343,0.2379399985074997,35\n1K6H_A,2,1F9L_A,0.8078426122665405,0.18474000692367554,22\n1K6H_A,3,1CQ5_A,0.6301034092903137,0.2713100016117096,43\n1K6H_A,4,1EI2_A,0.4722345769405365,0.26212000846862793,25\n1K6H_A,5,1IKD_A,0.45713895559310913,0.17653000354766846,22\n8DC2_B,1,2KUW_A,0.5663735866546631,0.2185799926519394,48\n8DC2_B,2,7V06_A,0.5403347015380859,0.2735300064086914,43\n8DC2_B,3,8DG5_E,0.504845917224884,0.25231000781059265,59\n8DC2_B,4,6ZM5_w,0.482449471950531,0.1828099936246872,68\n8DC2_B,5,6NOA_A,0.46498969197273254,0.26372000575065613,56\n9EOW_A,1,2N3O_B,0.6154413819313049,0.18133999407291412,23\n9EOW_A,2,7REX_B,0.587918221950531,0.1618800014257431,34\n9EOW_A,3,1PJY_A,0.5872758626937866,0.21628999710083008,22\n9EOW_A,4,8H0I_Y,0.5759015083312988,0.09234999865293503,20\n9EOW_A,5,2PXF_B,0.5520257949829102,0.14153000712394714,49\n1ZBH_E,1,1KKS_A,0.6511451005935669,0.41760000586509705,24\n1ZBH_E,2,1MFJ_A,0.5867458581924438,0.302619993686676,20\n1ZBH_E,3,2G1W_A,0.5134977102279663,0.16344000399112701,22\n1ZBH_E,4,2A43_A,0.49977028369903564,0.21206000447273254,26\n1ZBH_E,5,1NA2_A,0.47980743646621704,0.24457000195980072,30\n1FYP_A,1,1EBR_A,0.6945757269859314,0.18851999938488007,30\n1FYP_A,2,1F9L_A,0.6249383687973022,0.15929000079631805,22\n1FYP_A,3,1FMN_A,0.5621455311775208,0.1837500035762787,35\n1FYP_A,4,1TLR_A,0.5257852673530579,0.14166000485420227,23\n1FYP_A,5,1BVJ_A,0.498908668756485,0.2031400054693222,23\n8SQJ_O,1,7NQ4_C,0.5902812480926514,0.2976199984550476,20\n8SQJ_O,2,8HMZ_3,0.5293789505958557,0.2658900022506714,42\n8SQJ_O,3,7PMQ_G,0.5132269263267517,0.22946999967098236,42\n8SQJ_O,4,6I1K_B,0.49411848187446594,0.23002000153064728,40\n8SQJ_O,5,1YSV_A,0.4651992619037628,0.2622399926185608,27\n7KUB_A,1,2J28_8,0.5842832326889038,0.3951700031757355,74\n7KUB_A,2,3SIU_C,0.5765301585197449,0.2021300047636032,28\n7KUB_A,3,2IHX_B,0.5064874291419983,0.3095000088214874,75\n7KUB_A,4,6ZJ3_LL,0.5043107867240906,0.29497000575065613,90\n7KUB_A,5,2MIY_A,0.4912986159324646,0.27219998836517334,59\n7DCO_H,1,2LKR_A,0.5309372544288635,0.17944000661373138,111\n7DCO_H,2,6JDV_B,0.5023421049118042,0.15914000570774078,147\n7DCO_H,3,5ZWO_B,0.4859465956687927,0.15689000487327576,214\n7DCO_H,4,1L8V_A,0.47596776485443115,0.14204999804496765,157\n7DCO_H,5,6AZ3_8,0.47243842482566833,0.14422999322414398,118\n6EXN_I,1,2KUV_A,0.6070822477340698,0.18328000605106354,48\n6EXN_I,2,2KUU_A,0.6061076521873474,0.19238999485969543,48\n6EXN_I,3,3J0L_1,0.4881380498409271,0.15580999851226807,50\n6EXN_I,4,2HUA_A,0.4527665972709656,0.14565999805927277,40\n6EXN_I,5,2K66_A,0.4486030340194702,0.12432000041007996,22\n9AUF_B,1,8T7S_B,0.6123781204223633,0.3048500120639801,98\n9AUF_B,2,7R6K_1,0.5032604932785034,0.13871000707149506,152\n9AUF_B,3,8WR4_N,0.500470757484436,0.3449299931526184,127\n9AUF_B,4,7PKT_5,0.49599331617355347,0.2596699893474579,149\n9AUF_B,5,8APN_A3,0.4732127785682678,0.22318999469280243,207\n2KX8_A,1,1BAU_A,0.5828821659088135,0.21953999996185303,23\n2KX8_A,2,1NBK_A,0.5687569379806519,0.2631399929523468,34\n2KX8_A,3,1NA2_A,0.5540429949760437,0.27987000346183777,30\n2KX8_A,4,1S03_A,0.5397313237190247,0.28391000628471375,47\n2KX8_A,5,2HEM_A,0.5369925498962402,0.1502400040626526,24\n2OM7_C,1,1QZW_H,0.5700085163116455,0.2300499975681305,47\n2OM7_C,2,1Z43_A,0.5064293742179871,0.32930999994277954,101\n2OM7_C,3,1YSH_B,0.4881948232650757,0.482479989528656,101\n2OM7_C,4,2OIH_B,0.48617684841156006,0.19993999600410461,75\n2OM7_C,5,2HOK_A,0.4675371050834656,0.21971000730991364,83\n2NOQ_B,1,1E95_A,0.6593261957168579,0.1895499974489212,36\n2NOQ_B,2,2HGH_B,0.5144574642181396,0.22256000339984894,55\n2NOQ_B,3,2AB4_B,0.5090517401695251,0.21734000742435455,20\n2NOQ_B,4,1MNX_A,0.4727151393890381,0.21977999806404114,42\n2NOQ_B,5,1UN6_E,0.47160804271698,0.19558000564575195,61\n2H0S_B,1,1S9S_A,0.481963574886322,0.19561000168323517,101\n2H0S_B,2,1U9S_A,0.4795900881290436,0.29107001423835754,161\n2H0S_B,3,1NBS_B,0.46618834137916565,0.257779985666275,155\n2H0S_B,4,2GIS_A,0.4606412947177887,0.2317200005054474,94\n2H0S_B,5,2GO5_9,0.45073309540748596,0.2074200063943863,90\n7KI3_B,1,1NBR_A,0.5853705406188965,0.13120999932289124,29\n7KI3_B,2,2L3C_B,0.5436311364173889,0.18512000143527985,34\n7KI3_B,3,3SNP_D,0.518592357635498,0.21513999998569489,30\n7KI3_B,4,5DE5_A,0.42881953716278076,0.17726999521255493,35\n7KI3_B,5,6G63_B,0.40336012840270996,0.14399999380111694,23\n2NC0_A,1,2KZL_A,0.6465392112731934,0.14959000051021576,55\n2NC0_A,2,1NEM_A,0.6049968600273132,0.1891999989748001,23\n2NC0_A,3,1N8X_A,0.6045355796813965,0.17392000555992126,36\n2NC0_A,4,2HW8_B,0.5962468385696411,0.2459300011396408,36\n2NC0_A,5,1NA2_A,0.5054287910461426,0.15922999382019043,30\n1J2B_D,1,1G59_D,0.820945680141449,0.3503200113773346,75\n1J2B_D,2,1QU3_T,0.819932222366333,0.352400004863739,75\n1J2B_D,3,1C0A_B,0.7341886758804321,0.33664000034332275,77\n1J2B_D,4,1I9V_A,0.6221505403518677,0.3399899899959564,76\n1J2B_D,5,1JGP_D,0.5366894602775574,0.319130003452301,74\n2N6W_A,1,2KZL_A,0.5381470918655396,0.18794000148773193,55\n2N6W_A,2,5CZZ_B,0.5148927569389343,0.29010000824928284,73\n2N6W_A,3,2N4L_A,0.4865879416465759,0.2598299980163574,53\n2N6W_A,4,2LWK_A,0.4777015447616577,0.23409999907016754,32\n2N6W_A,5,2KUR_A,0.47631892561912537,0.24421000480651855,48\n7QR3_D,1,1VC5_B,0.6548119783401489,0.35199999809265137,76\n7QR3_D,2,5FJ4_D,0.5944738984107971,0.3026899993419647,35\n7QR3_D,3,6XJZ_A,0.5410874485969543,0.26304998993873596,58\n7QR3_D,4,3EGZ_B,0.5220091342926025,0.3246699869632721,65\n7QR3_D,5,3AM1_B,0.4854259490966797,0.23964999616146088,81\n6G90_2,1,6D8N_B,0.5107060074806213,0.1989399939775467,159\n6G90_2,2,5IT9_i,0.4756332337856293,0.14162999391555786,192\n6G90_2,3,4V8M_BH,0.47281962633132935,0.15748000144958496,135\n6G90_2,4,3SUH_X,0.46071314811706543,0.17046000063419342,101\n6G90_2,5,2LKR_A,0.45836788415908813,0.17031000554561615,111\n3IZZ_D,1,2IHX_B,0.5399142503738403,0.13662999868392944,75\n3IZZ_D,2,3LWO_D,0.5119577646255493,0.16356000304222107,58\n3IZZ_D,3,3NPQ_B,0.5105851292610168,0.14274999499320984,54\n3IZZ_D,4,2OM7_G,0.4947443902492523,0.17036999762058258,54\n3IZZ_D,5,1B36_A,0.47059905529022217,0.13911999762058258,38\n7ABI_2,1,6RM3_L70,0.5125238299369812,0.22991999983787537,119\n7ABI_2,2,7A01_E1,0.5024340748786926,0.1500999927520752,153\n7ABI_2,3,3JCS_7,0.47499579191207886,0.1832599937915802,171\n7ABI_2,4,1GID_A,0.4672805666923523,0.1917099952697754,158\n7ABI_2,5,6RXX_C2,0.4611159861087799,0.16734999418258667,232\n1I6U_C,1,1IKD_A,0.6347823143005371,0.17823000252246857,22\n1I6U_C,2,1EXY_A,0.5591350793838501,0.22508999705314636,33\n1I6U_C,3,1BGZ_A,0.5287767052650452,0.22777999937534332,23\n1I6U_C,4,1E8O_E,0.5199734568595886,0.31516000628471375,50\n1I6U_C,5,1ULL_A,0.5012918710708618,0.18934999406337738,35\n7P0V_B,1,1S2F_A,0.6756752133369446,0.30577999353408813,23\n7P0V_B,2,2NUE_C,0.6166113018989563,0.27090999484062195,46\n7P0V_B,3,1RHT_A,0.6012672185897827,0.16474999487400055,24\n7P0V_B,4,2HEM_A,0.5986198782920837,0.15493999421596527,24\n7P0V_B,5,6XH3_D,0.5694559812545776,0.20520000159740448,27\n7B5K_z,1,4WC3_B,0.849618136882782,0.5432699918746948,76\n7B5K_z,2,7AQC_T,0.8348549008369446,0.5819299817085266,76\n7B5K_z,3,1C0A_B,0.773678183555603,0.5047100186347961,77\n7B5K_z,4,5EL5_1L,0.7410887479782104,0.5757799744606018,76\n7B5K_z,5,3VJR_D,0.7254491448402405,0.3590500056743622,36\n1IVS_C,1,1QU3_T,0.7843254804611206,0.6213799715042114,75\n1IVS_C,2,1C0A_B,0.7063974738121033,0.5709499716758728,77\n1IVS_C,3,1FIR_A,0.6925130486488342,0.5628700256347656,76\n1IVS_C,4,1EXD_B,0.6700018644332886,0.5486400127410889,73\n1IVS_C,5,1H4S_T,0.6486378312110901,0.6391199827194214,77\n6TPQ_V,1,6DDG_2,0.9364193081855774,0.7837299704551697,115\n6TPQ_V,2,3J5L_B,0.8913963437080383,0.8216300010681152,118\n6TPQ_V,3,4V7Z_DB,0.8457123041152954,0.7904700040817261,122\n6TPQ_V,4,5XXB_3,0.5620900392532349,0.7338500022888184,124\n6TPQ_V,5,4L81_A,0.4864674210548401,0.19426999986171722,96\n4QEI_C,1,2MS0_B,0.7096870541572571,0.2764799892902374,71\n4QEI_C,2,486D_A,0.6818662881851196,0.45598000288009644,74\n4QEI_C,3,2D6F_E,0.6185218691825867,0.6560999751091003,74\n4QEI_C,4,3ADC_D,0.5504258275032043,0.5273100137710571,92\n4QEI_C,5,1A51_A,0.5132460594177246,0.17393000423908234,41\n2JPP_D,1,1PJY_A,0.6603806018829346,0.23005999624729156,22\n2JPP_D,2,2GRW_A,0.5952622890472412,0.22203999757766724,22\n2JPP_D,3,1IE2_A,0.5345020890235901,0.19920000433921814,22\n2JPP_D,4,1KP7_A,0.5233195424079895,0.24824999272823334,30\n2JPP_D,5,1NA2_A,0.5080350637435913,0.20864999294281006,30\n2AU4_A,1,1OSW_A,0.5683035254478455,0.160180002450943,23\n2AU4_A,2,1S2F_A,0.5658538341522217,0.14685000479221344,23\n2AU4_A,3,1B36_A,0.5499009490013123,0.15928000211715698,38\n2AU4_A,4,1F7Y_B,0.5435705780982971,0.1844400018453598,57\n2AU4_A,5,1VFG_D,0.49854978919029236,0.1658100038766861,34\n6G7Z_A,1,6ERI_Ax,0.4764344394207001,0.24455000460147858,118\n6G7Z_A,2,2GIS_A,0.47465941309928894,0.19470000267028809,94\n6G7Z_A,3,3UD3_R,0.4740172326564789,0.2065799981355667,92\n6G7Z_A,4,3KTV_C,0.46427038311958313,0.1962900012731552,108\n6G7Z_A,5,4D61_j,0.4484979808330536,0.27908000349998474,201\n8UZB_B,1,8HUD_B,0.5385209918022156,0.5186100006103516,75\n8UZB_B,2,6JDQ_B,0.5087900161743164,0.651639997959137,135\n8UZB_B,3,5X2G_B,0.4989112615585327,0.5310199856758118,93\n8UZB_B,4,1QU3_T,0.4933907091617584,0.18681000173091888,75\n8UZB_B,5,8SP9_C,0.4712480902671814,0.3059900104999542,153\n7QIZ_5,1,6QZP_L7,0.8848931193351746,0.9660099744796753,120\n7QIZ_5,2,4V8P_C3,0.8730541467666626,0.9629799723625183,120\n7QIZ_5,3,6RM3_L70,0.751555323600769,0.8772100210189819,119\n7QIZ_5,4,5XY3_3,0.6634170413017273,0.9056199789047241,118\n7QIZ_5,5,4V7Z_DB,0.5988917946815491,0.725820004940033,122\n3IZZ_E,1,1QZW_H,0.5447360277175903,0.23010000586509705,47\n3IZZ_E,2,3KTW_C,0.5269348621368408,0.28411999344825745,96\n3IZZ_E,3,3NDB_M,0.49546658992767334,0.4050399959087372,136\n3IZZ_E,4,2OIH_B,0.49134230613708496,0.1838199943304062,75\n3IZZ_E,5,3IWN_B,0.4896319806575775,0.32714998722076416,93\n1D6K_B,1,1A51_A,0.9092149138450623,0.2758899927139282,41\n1D6K_B,2,1EBS_A,0.5974423885345459,0.25029000639915466,29\n1D6K_B,3,484D_B,0.5212018489837646,0.14768999814987183,27\n1D6K_B,4,1NEM_A,0.4732923209667206,0.20225000381469727,23\n1D6K_B,5,1TLR_A,0.44804003834724426,0.1739799976348877,23\n1EC6_D,1,1IKD_A,0.48310229182243347,0.14836999773979187,22\n1EC6_D,2,1HMH_E,0.4665641784667969,0.23635999858379364,34\n1EC6_D,3,1RHT_A,0.41924116015434265,0.17225000262260437,24\n1EC6_D,4,1BVJ_A,0.4119645059108734,0.21717999875545502,23\n1EC6_D,5,1SCL_A,0.4105069935321808,0.23040999472141266,29\n2MQT_A,1,1L1W_A,0.5714846253395081,0.2597000002861023,29\n2MQT_A,2,1EFW_C,0.5215358138084412,0.2300499975681305,73\n2MQT_A,3,3W1K_G,0.4981687664985657,0.30838000774383545,95\n2MQT_A,4,2GIP_A,0.48357897996902466,0.22380000352859497,28\n2MQT_A,5,2CT8_C,0.4768346846103668,0.199070006608963,74\n8K15_C,1,3BWP_A,0.6423407793045044,0.6863899827003479,412\n8K15_C,2,5J02_A,0.6270889639854431,0.7839599847793579,418\n8K15_C,3,4E8V_A,0.6151808500289917,0.7358999848365784,393\n8K15_C,4,8TJV_A,0.4938841462135315,0.17130999267101288,417\n8K15_C,5,7UVT_A,0.48680976033210754,0.2691099941730499,387\n5WWR_D,1,5EL5_1L,0.7910504341125488,0.48146000504493713,76\n5WWR_D,2,1FIR_A,0.7771159410476685,0.5767499804496765,76\n5WWR_D,3,2DR2_B,0.7616980075836182,0.5843999981880188,75\n5WWR_D,4,4V6U_A0,0.7274364233016968,0.6492699980735779,76\n5WWR_D,5,4YYE_C,0.6399658918380737,0.567520022392273,76\n5LZD_x,1,2QH3_A,0.5223399996757507,0.11665000021457672,23\n5LZD_x,2,2PXP_B,0.5118528008460999,0.17016999423503876,49\n5LZD_x,3,4TZP_B,0.4812418520450592,0.13502000272274017,70\n5LZD_x,4,2LI4_A,0.4782945215702057,0.12021999806165695,32\n5LZD_x,5,2M22_A,0.47001054883003235,0.1700800061225891,23\n4PKD_V,1,3K0J_E,0.5941630005836487,0.29583999514579773,87\n4PKD_V,2,2RO2_A,0.5172865390777588,0.2803800106048584,23\n4PKD_V,3,2LDL_A,0.5101994872093201,0.25633999705314636,27\n4PKD_V,4,1R7Z_A,0.4967857599258423,0.2101300060749054,34\n4PKD_V,5,3ZN8_G,0.4625352919101715,0.32106998562812805,88\n6G7Z_B,1,2N8V_X,0.529865562915802,0.1873299926519394,70\n6G7Z_B,2,3SNP_D,0.5296904444694519,0.1712000072002411,30\n6G7Z_B,3,2L1F_A,0.49198949337005615,0.21819999814033508,65\n6G7Z_B,4,2F88_A,0.4856061637401581,0.20806999504566193,34\n6G7Z_B,5,3Q51_A,0.4644737243652344,0.15591999888420105,33\n1YNG_A,1,1N66_A,0.4661574363708496,0.19808000326156616,22\n1YNG_A,2,1LVJ_A,0.45530030131340027,0.1826300024986267,31\n1YNG_A,3,1MT4_A,0.4452427923679352,0.25922998785972595,24\n1YNG_A,4,1Y27_X,0.40242260694503784,0.22446000576019287,68\n1YNG_A,5,1OOA_D,0.3923981189727783,0.16208000481128693,29\n5MYJ_BB,1,5ND9_B,0.7171221971511841,0.8739200234413147,114\n5MYJ_BB,2,4V69_BA,0.6826139092445374,0.8619899749755859,117\n5MYJ_BB,3,5XXB_3,0.5265005826950073,0.7354699969291687,124\n5MYJ_BB,4,4V61_BC,0.4708345830440521,0.24086999893188477,103\n5MYJ_BB,5,4YYE_C,0.46420663595199585,0.2062699943780899,76\n1ET4_B,1,1MME_D,0.53025883436203,0.17714999616146088,25\n1ET4_B,2,3PHP_A,0.49961718916893005,0.14466999471187592,23\n1ET4_B,3,1EXY_A,0.4841250777244568,0.1511400043964386,33\n1ET4_B,4,1RNK_A,0.45453953742980957,0.15658999979496002,34\n1ET4_B,5,1C0A_B,0.41786623001098633,0.1796099990606308,77\n5XXB_4,1,4V6I_DB,0.9651229381561279,0.8043699860572815,158\n5XXB_4,2,4V8P_B2,0.8713057041168213,0.8896700143814087,154\n5XXB_4,3,4V3P_L2,0.8130241632461548,0.7789000272750854,159\n5XXB_4,4,1Y0Q_A,0.4840036928653717,0.18709999322891235,229\n5XXB_4,5,3J16_J,0.4540398120880127,0.1910800039768219,233\n7DD4_A,1,1A51_A,0.5992339253425598,0.23125000298023224,41\n7DD4_A,2,1QWB_A,0.5815820693969727,0.17486000061035156,26\n7DD4_A,3,1L3D_A,0.568873941898346,0.2059900015592575,28\n7DD4_A,4,1HLX_A,0.527846097946167,0.2195899933576584,20\n7DD4_A,5,3F4G_Y,0.5144088864326477,0.2223300039768219,56\n1YNC_A,1,1N66_A,0.4707505702972412,0.1965699940919876,22\n1YNC_A,2,1LVJ_A,0.45840248465538025,0.17728999257087708,31\n1YNC_A,3,1MT4_A,0.44816845655441284,0.2809099853038788,24\n1YNC_A,4,1RFR_A,0.42513149976730347,0.26489999890327454,30\n1YNC_A,5,1F1T_A,0.42156505584716797,0.2080399990081787,38\n6TNN_V,1,6DDG_2,0.973606288433075,0.814300000667572,115\n6TNN_V,2,4V69_BA,0.9066507816314697,0.8539000153541565,117\n6TNN_V,3,5V8I_1B,0.8590144515037537,0.8300300240516663,120\n6TNN_V,4,5XXB_3,0.5793853998184204,0.7579500079154968,124\n6TNN_V,5,4OQU_A,0.5027611255645752,0.19896000623703003,97\n2N6S_A,1,2LDL_A,0.5968925356864929,0.30524998903274536,27\n2N6S_A,2,2KTZ_A,0.5894944667816162,0.21565000712871552,38\n2N6S_A,3,1EI2_A,0.5887684226036072,0.2555899918079376,25\n2N6S_A,4,2N4L_A,0.5511013269424438,0.4516200125217438,53\n2N6S_A,5,2KUU_A,0.5328333973884583,0.28294000029563904,48\n5F9H_B,1,2L3C_B,0.5627238154411316,0.4437499940395355,34\n5F9H_B,2,1TLR_A,0.45081377029418945,0.20634999871253967,23\n5F9H_B,3,2LV0_A,0.44436195492744446,0.27483999729156494,24\n5F9H_B,4,5A17_A,0.42453041672706604,0.21616999804973602,32\n5F9H_B,5,4V6R_AC,0.411253958940506,0.09205999970436096,47\n2NC1_A,1,1U63_B,0.5831376910209656,0.21377000212669373,49\n2NC1_A,2,3AMT_B,0.5705150365829468,0.1913899928331375,78\n2NC1_A,3,4PDB_I,0.5390546321868896,0.21844999492168427,38\n2NC1_A,4,4ZT9_D,0.5210254192352295,0.20533999800682068,85\n2NC1_A,5,5DCV_D,0.49815985560417175,0.18942999839782715,51\n8UBA_I,1,8VCI_A,0.5097113251686096,0.19554999470710754,118\n8UBA_I,2,8OVJ_5,0.5085301995277405,0.1884399950504303,135\n8UBA_I,3,8IBZ_E,0.5040438771247864,0.2088800072669983,203\n8UBA_I,4,6UES_A,0.4875545799732208,0.17973999679088593,119\n8UBA_I,5,3GX7_A,0.4736954867839813,0.16776999831199646,94\n8QPP_Y,1,8A63_B,1.041507363319397,0.9427400231361389,114\n8QPP_Y,2,6DDG_2,0.9300113916397095,0.8486499786376953,115\n8QPP_Y,3,7K54_2,0.9019323587417603,0.8892800211906433,120\n8QPP_Y,4,5V8I_1B,0.8849127888679504,0.8528100252151489,120\n8QPP_Y,5,7F0D_B,0.7906134128570557,0.845740020275116,115\n2N6X_A,1,1S2F_A,0.577937662601471,0.1624400019645691,23\n2N6X_A,2,1FMN_A,0.5510565638542175,0.1471800059080124,35\n2N6X_A,3,1EBS_A,0.5472100377082825,0.15637999773025513,29\n2N6X_A,4,2K66_A,0.5208116173744202,0.13485999405384064,22\n2N6X_A,5,2L3C_B,0.4990527033805847,0.1829099953174591,34\n1YSH_F,1,1HMH_E,0.5552036762237549,0.20950999855995178,34\n1YSH_F,2,1KPY_A,0.49149665236473083,0.12351000308990479,33\n1YSH_F,3,1RLG_D,0.490569531917572,0.2052599936723709,25\n1YSH_F,4,1QZW_H,0.4513661861419678,0.1731099933385849,47\n1YSH_F,5,1G1X_I,0.42868828773498535,0.16473999619483948,41\n1H3E_B,1,1C0A_B,0.5986678004264832,0.5376200079917908,77\n1H3E_B,2,1GTR_B,0.5974891781806946,0.5368000268936157,74\n1H3E_B,3,1H4S_T,0.5788280963897705,0.5452399849891663,77\n1H3E_B,4,1QU3_T,0.57545006275177,0.551289975643158,75\n1H3E_B,5,1EUQ_B,0.5750744938850403,0.5372300148010254,72\n5IEM_A,1,4PDB_I,0.5730928182601929,0.2673099935054779,38\n5IEM_A,2,2N3O_B,0.5562739372253418,0.24954000115394592,23\n5IEM_A,3,2HUA_A,0.5410342216491699,0.23443999886512756,40\n5IEM_A,4,1BGZ_A,0.5042898058891296,0.1927099972963333,23\n5IEM_A,5,1MJI_D,0.4767356216907501,0.20735999941825867,34\n4V8M_BD,1,1FFK_9,0.5231403112411499,0.7689300179481506,122\n4V8M_BD,2,3CUL_D,0.512015163898468,0.2291399985551834,92\n4V8M_BD,3,1FOQ_E,0.4773482084274292,0.23266999423503876,120\n4V8M_BD,4,2GO5_A,0.4548715353012085,0.20298999547958374,127\n4V8M_BD,5,4FRG_X,0.44751885533332825,0.20562000572681427,84\n6F4H_B,1,1AJU_A,0.689452052116394,0.1523600071668625,30\n6F4H_B,2,2GIO_A,0.6828195452690125,0.23529000580310822,29\n6F4H_B,3,5FJ4_D,0.6024770140647888,0.5931400060653687,35\n6F4H_B,4,4X4P_H,0.5949081778526306,0.23803000152111053,28\n6F4H_B,5,4A4S_A,0.5546113848686218,0.1681700050830841,22\n2MI0_B,1,1KAJ_A,0.5712059140205383,0.20106999576091766,32\n2MI0_B,2,1K8W_B,0.5527850389480591,0.2551800012588501,22\n2MI0_B,3,1F9L_A,0.5479183793067932,0.21998000144958496,22\n2MI0_B,4,1BVJ_A,0.5238296985626221,0.18258999288082123,23\n2MI0_B,5,1MT4_A,0.4819144606590271,0.21411000192165375,24\n7Q7Z_C,1,1T28_A,0.6372265815734863,0.13687999546527863,34\n7Q7Z_C,2,1ULL_A,0.5557354092597961,0.18711000680923462,35\n7Q7Z_C,3,2X7N_A,0.5143076777458191,0.23750999569892883,28\n7Q7Z_C,4,2ANR_B,0.4290412962436676,0.18679000437259674,24\n7Q7Z_C,5,2KUV_A,0.4160398244857788,0.19068999588489532,48\n4RUM_A,1,3RW6_F,0.5202431082725525,0.2531000077724457,62\n4RUM_A,2,1EUY_B,0.5078191757202148,0.23660999536514282,74\n4RUM_A,3,1RMN_A,0.5066585540771484,0.2352299988269806,49\n4RUM_A,4,3J0O_h,0.49125778675079346,0.25251999497413635,111\n4RUM_A,5,2YGH_A,0.4845631420612335,0.24759000539779663,95\n2J37_Z,1,1X8W_C,0.4831463098526001,0.16687999665737152,237\n2J37_Z,2,1Y0Q_A,0.4715134799480438,0.17407000064849854,229\n2J37_Z,3,1X8W_D,0.47080761194229126,0.16238999366760254,247\n2J37_Z,4,1GRZ_B,0.47056394815444946,0.17776000499725342,247\n8RFJ_H,1,4CXH_a,0.5698126554489136,0.09301000088453293,48\n8RFJ_H,2,4X4S_B,0.5449052453041077,0.11744000017642975,37\n8RFJ_H,3,4U7U_X,0.5304294228553772,0.24073000252246857,61\n8RFJ_H,4,8YHA_C,0.5123183131217957,0.22427000105381012,61\n8RFJ_H,5,1H4S_T,0.5025299787521362,0.1197500005364418,77\n7OIA_z,1,5KCS_1x,0.6017767786979675,0.5459799766540527,77\n7OIA_z,2,1QU3_T,0.5642274618148804,0.5371800065040588,75\n7OIA_z,3,4YYE_C,0.5389792323112488,0.5669999718666077,76\n7OIA_z,4,2CT8_C,0.5311932563781738,0.46834999322891235,74\n7OIA_z,5,6ZM5_w,0.5193817615509033,0.4985800087451935,68\n7A5P_2,1,6RM3_L70,0.5448339581489563,0.1941000074148178,119\n7A5P_2,2,1GID_A,0.4873727262020111,0.1789799928665161,158\n7A5P_2,3,5O9Z_4,0.4812701940536499,0.16458000242710114,145\n7A5P_2,4,5IT9_i,0.45485562086105347,0.17263999581336975,192\n7A5P_2,5,6AEG_A,0.4521465003490448,0.13391000032424927,100\n4C4W_D,1,3EGZ_B,0.6689010858535767,0.37084001302719116,65\n4C4W_D,2,2OIH_B,0.5556945204734802,0.3985300064086914,75\n4C4W_D,3,1TXS_A,0.5555921196937561,0.14624999463558197,38\n4C4W_D,4,1XHP_A,0.5361917614936829,0.20021000504493713,32\n4C4W_D,5,1WSU_F,0.4644675850868225,0.25470998883247375,23\n1BYJ_A,1,1EBR_A,0.6421557068824768,0.14475999772548676,30\n1BYJ_A,2,1TLR_A,0.5858381986618042,0.16461999714374542,23\n1BYJ_A,3,1AUD_B,0.5703256726264954,0.22809000313282013,30\n1BYJ_A,4,1FMN_A,0.5622605681419373,0.17513999342918396,35\n1BYJ_A,5,1ULL_A,0.5360342860221863,0.18246999382972717,35\n4V6P_AB,1,3WFQ_B,0.8614401817321777,0.5250800251960754,73\n4V6P_AB,2,4MGN_B,0.7520495057106018,0.4665699899196625,75\n4V6P_AB,3,2CT8_C,0.7419261932373047,0.5146499872207642,74\n4V6P_AB,4,4JXZ_B,0.7111281156539917,0.5798100233078003,75\n4V6P_AB,5,2ZZN_C,0.6758015155792236,0.44802001118659973,75\n5LJ3_I,1,3J0L_1,0.5793655514717102,0.1182899996638298,50\n5LJ3_I,2,2KUU_A,0.5725681185722351,0.12451999634504318,48\n5LJ3_I,3,2N2P_A,0.5500170588493347,0.11359000205993652,23\n5LJ3_I,4,3Q51_A,0.5311489105224609,0.09820999950170517,33\n5LJ3_I,5,4TUW_C,0.38934293389320374,0.12409999966621399,28\n4V6X_BC,1,3AMT_B,0.7288615703582764,0.6289100050926208,78\n4V6X_BC,2,3WFQ_B,0.645277202129364,0.7475299835205078,73\n4V6X_BC,3,3OUY_C,0.601898193359375,0.29653000831604004,35\n4V6X_BC,4,1U3K_A,0.571203887462616,0.17764000594615936,38\n4V6X_BC,5,4FRG_X,0.5120289921760559,0.2648000121116638,84\n3J2C_O,1,3J0O_h,0.5147718787193298,0.4245699942111969,111\n3J2C_O,2,3IRW_R,0.49510103464126587,0.23863999545574188,92\n3J2C_O,3,4ERJ_A,0.4875974953174591,0.24233999848365784,161\n3J2C_O,4,3IIN_B,0.45956194400787354,0.25435999035835266,197\n3J2C_O,5,1Z43_A,0.4586673676967621,0.2595300078392029,101\n6I9R_B,1,6R84_B,0.4996820092201233,0.3901999890804291,76\n6I9R_B,2,6MXQ_A,0.49300065636634827,0.2108200043439865,49\n6I9R_B,3,1QA6_D,0.4850957989692688,0.24437999725341797,58\n6I9R_B,4,5FQ5_A,0.44961017370224,0.21663999557495117,84\n6I9R_B,5,4YYE_C,0.4457833468914032,0.39675000309944153,76\n8HIO_B,1,1G1X_I,0.5826812386512756,0.17163999378681183,41\n8HIO_B,2,6ORD_QY,0.5824739336967468,0.17816999554634094,76\n8HIO_B,3,7AQC_T,0.5652968287467957,0.1540900021791458,76\n8HIO_B,4,7ELR_A,0.5474423170089722,0.25290000438690186,45\n8HIO_B,5,5DE5_A,0.4814731776714325,0.20468999445438385,35\n2N2O_A,1,1HVU_F,0.5431472063064575,0.18188999593257904,30\n2N2O_A,2,3P22_E,0.4771185517311096,0.12640999257564545,40\n2N2O_A,3,2M22_A,0.47244325280189514,0.15613000094890594,23\n2N2O_A,4,1JP0_A,0.4554257392883301,0.18238000571727753,21\n2N2O_A,5,4JRC_A,0.4349619746208191,0.1805099993944168,57\n4P8Z_A,1,4GMA_Z,0.4791097939014435,0.2102999985218048,210\n4P8Z_A,2,4KQY_A,0.47407037019729614,0.18233999609947205,119\n4P8Z_A,3,1L8V_A,0.47250309586524963,0.2429399937391281,157\n4P8Z_A,4,3IZD_A,0.4709976017475128,0.17924000322818756,151\n4P8Z_A,5,4GXY_A,0.4703758955001831,0.22982999682426453,172\n7L49_E,1,2QBZ_X,0.522861123085022,0.20619000494480133,161\n7L49_E,2,2LKR_A,0.49313437938690186,0.1966399997472763,111\n7L49_E,3,4FRN_A,0.4819859266281128,0.1590999960899353,102\n7L49_E,4,4AOB_A,0.48026788234710693,0.22095000743865967,94\n7L49_E,5,4W90_C,0.47660940885543823,0.1553799957036972,119\n4KR3_C,1,4MGN_B,0.6896215677261353,0.6690700054168701,75\n4KR3_C,2,486D_A,0.6738184690475464,0.4653699994087219,74\n4KR3_C,3,4ARI_B,0.6573574542999268,0.5649499893188477,87\n4KR3_C,4,1WZ2_D,0.6501157283782959,0.5659999847412109,88\n4KR3_C,5,1G59_D,0.6484676003456116,0.6514999866485596,75\n8BTD_v,1,7ASE_1,1.027192234992981,0.49606001377105713,75\n8BTD_v,2,5OA3_1,0.9296861886978149,0.45774000883102417,75\n8BTD_v,3,6R6G_2,0.7916362285614014,0.5489599704742432,75\n8BTD_v,4,6NWY_XV,0.7124648690223694,0.4452100098133087,77\n8BTD_v,5,3AMT_B,0.6900463700294495,0.5005099773406982,78\n9BZ1_B,1,4ZNP_B,0.6706870198249817,0.5642399787902832,73\n9BZ1_B,2,8KAG_A,0.5306771397590637,0.210999995470047,98\n9BZ1_B,3,3RKF_A,0.51320880651474,0.24679000675678253,67\n9BZ1_B,4,4PQV_A,0.4994114935398102,0.19246000051498413,68\n9BZ1_B,5,6WTL_A,0.49600955843925476,0.24192999303340912,124\n3DKN_F,1,1JBR_D,0.5603995323181152,0.23488999903202057,31\n3DKN_F,2,1NBR_A,0.5278168320655823,0.2030400037765503,29\n3DKN_F,3,484D_B,0.5238253474235535,0.22620999813079834,27\n3DKN_F,4,1EBR_A,0.4977797269821167,0.1478700041770935,30\n3DKN_F,5,2CT8_C,0.4491450786590576,0.2819899916648865,74\n3DKN_D,1,1XPF_A,0.5851296782493591,0.228860005736351,23\n3DKN_D,2,1YSV_A,0.5291526317596436,0.20137999951839447,27\n3DKN_D,3,1RLG_D,0.5284592509269714,0.14147000014781952,25\n3DKN_D,4,1BGZ_A,0.5186102390289307,0.1813099980354309,23\n3DKN_D,5,2IXY_A,0.4605655372142792,0.15735000371932983,27\n6ZM5_B,1,6Q8Y_m,0.5077958703041077,0.4393799901008606,75\n6ZM5_B,2,4V4I_0,0.506988525390625,0.4071100056171417,76\n6ZM5_B,3,6R84_B,0.5065147280693054,0.44582000374794006,76\n6ZM5_B,4,1QA6_D,0.4988686442375183,0.2595599889755249,58\n6ZM5_B,5,4YYE_C,0.4712451100349426,0.4689899981021881,76\n8IPB_TB,1,7QEP_2,0.8440796732902527,0.8840500116348267,119\n8IPB_TB,2,6QZP_L7,0.8324438333511353,0.9619500041007996,120\n8IPB_TB,3,8P60_K70,0.7644834518432617,0.8916400074958801,119\n8IPB_TB,4,5XY3_3,0.656199038028717,0.9006800055503845,118\n8IPB_TB,5,4V7Z_DB,0.5654414296150208,0.7244700193405151,122\n4V6W_BC,1,2CT8_C,0.7061265110969543,0.681190013885498,74\n4V6W_BC,2,3WFQ_B,0.6322048306465149,0.7632499933242798,73\n4V6W_BC,3,2DR2_B,0.6000317931175232,0.6380800008773804,75\n4V6W_BC,4,1KPD_A,0.5597341060638428,0.13982999324798584,32\n4V6W_BC,5,3WC1_Q,0.5127238035202026,0.6775500178337097,75\n1MFK_A,1,1KP7_A,0.62679123878479,0.21254999935626984,30\n1MFK_A,2,1JP0_A,0.6044414639472961,0.14347000420093536,21\n1MFK_A,3,1CQ5_A,0.5998124480247498,0.22648000717163086,43\n1MFK_A,4,1F79_A,0.5205079913139343,0.1901399940252304,27\n1MFK_A,5,484D_B,0.5117179751396179,0.32460999488830566,27\n6D12_C,1,2MIS_A,0.6240984797477722,0.19171999394893646,26\n6D12_C,2,1EBS_A,0.5899110436439514,0.2173600047826767,29\n6D12_C,3,5DE5_A,0.5770447850227356,0.1824900060892105,35\n6D12_C,4,2QH2_A,0.5651617050170898,0.150969997048378,24\n6D12_C,5,2LHP_A,0.5271335244178772,0.20615999400615692,37\n2NBY_A,1,2M12_A,0.6403321027755737,0.2492700070142746,23\n2NBY_A,2,1AJU_A,0.6156818270683289,0.24722999334335327,30\n2NBY_A,3,1LVJ_A,0.5942681431770325,0.17851999402046204,31\n2NBY_A,4,2GV3_A,0.5348444581031799,0.23002000153064728,22\n2NBY_A,5,2LK3_A,0.5299540162086487,0.20506000518798828,24\n4QOZ_A,1,4TUX_C,0.931600034236908,0.46209999918937683,26\n4QOZ_A,2,1NYI_B,0.5693150758743286,0.1409900039434433,24\n4QOZ_A,3,2HEM_A,0.5276215076446533,0.1782200038433075,24\n4QOZ_A,4,1Z31_A,0.455779492855072,0.16460999846458435,32\n4QOZ_A,5,2M21_A,0.421162486076355,0.1549299955368042,21\n6SNJ_B,1,2JYF_B,0.6080722808837891,0.21589000523090363,43\n6SNJ_B,2,1PJY_A,0.5895915031433105,0.21041999757289886,22\n6SNJ_B,3,1BGZ_A,0.5737722516059875,0.1510699987411499,23\n6SNJ_B,4,1HLX_A,0.5634815692901611,0.21381999552249908,20\n6SNJ_B,5,4BW0_A,0.4649897813796997,0.18211999535560608,26\n3J3V_B,1,1FFK_9,0.718981921672821,0.6977099776268005,122\n3J3V_B,2,2ZNI_D,0.5056455135345459,0.17653000354766846,72\n3J3V_B,3,3NDB_M,0.4800293445587158,0.2596200108528137,136\n3J3V_B,4,3AM1_B,0.4631907641887665,0.158270001411438,81\n3J3V_B,5,1NBS_B,0.4598551392555237,0.22408999502658844,155\n4TS2_Y,1,1EI2_A,0.5908002257347107,0.1751900017261505,25\n4TS2_Y,2,2HNS_A,0.5396352410316467,0.16978999972343445,22\n4TS2_Y,3,2OM7_I,0.49688801169395447,0.1448500007390976,58\n4TS2_Y,4,1NBR_A,0.4896514117717743,0.1417900025844574,29\n4TS2_Y,5,1UN6_E,0.48197513818740845,0.16369999945163727,61\n1U2A_A,1,1EBR_A,0.492018461227417,0.27524998784065247,30\n1U2A_A,2,1EBS_A,0.47380679845809937,0.2135699987411499,29\n1U2A_A,3,1AJU_A,0.4451983869075775,0.22378000617027283,30\n1U2A_A,4,1MME_D,0.4252317249774933,0.24282999336719513,25\n5T5H_D,1,3JCS_8,0.9777787327766418,0.9282199740409851,121\n5T5H_D,2,4V6X_A7,0.7972103357315063,0.9012600183486938,121\n5T5H_D,3,4V6U_B3,0.6574985384941101,0.8021799921989441,126\n5T5H_D,4,3CUL_D,0.4798811674118042,0.2190600037574768,92\n5T5H_D,5,1U9S_A,0.47075265645980835,0.2853800058364868,161\n2TPK_A,1,1HMH_E,0.40739181637763977,0.19277000427246094,34\n2TPK_A,2,1MME_D,0.405446857213974,0.16373999416828156,25\n2TPK_A,3,1FMN_A,0.4018247127532959,0.20656000077724457,35\n2TPK_A,4,3PHP_A,0.3996342718601227,0.18494999408721924,23\n2TPK_A,5,1GTR_B,0.3811807632446289,0.22883999347686768,74\n8R08_1,1,8Y6O_P,0.5187562704086304,0.3565399944782257,135\n8R08_1,2,5A2Q_3,0.4886019229888916,0.30011001229286194,257\n8R08_1,3,7V9A_R,0.48710641264915466,0.18602000176906586,146\n8R08_1,4,8RXX_L3,0.48525744676589966,0.2448199987411499,216\n8R08_1,5,5M73_A,0.4783129096031189,0.2125599980354309,145\n7VPX_L,1,7UTN_C,0.502909779548645,0.2710300087928772,222\n7VPX_L,2,5O9Z_4,0.4921337962150574,0.19009999930858612,145\n7VPX_L,3,7V9A_R,0.4809896945953369,0.18118000030517578,146\n7VPX_L,4,5M73_A,0.47762951254844666,0.18754999339580536,145\n7VPX_L,5,6AZ3_3,0.4765467345714569,0.20529000461101532,211\n2NBX_A,1,4V4P_B1,0.5019473433494568,0.22439999878406525,78\n2NBX_A,2,1QU3_T,0.4963575601577759,0.1887499988079071,75\n2NBX_A,3,4YB1_R,0.4824305474758148,0.2687700092792511,91\n2NBX_A,4,3JBU_v,0.47913238406181335,0.2413100004196167,76\n2NBX_A,5,4W90_C,0.457904577255249,0.186599999666214,119\n4WFM_B,1,4JXZ_B,0.5872419476509094,0.20853999257087708,75\n4WFM_B,2,2V3C_M,0.5474956035614014,0.2592200040817261,96\n4WFM_B,3,2DU6_D,0.534077525138855,0.18323999643325806,71\n4WFM_B,4,1QZW_H,0.5190554261207581,0.2468400001525879,47\n4WFM_B,5,2OIU_P,0.5147165656089783,0.2159299999475479,71\n7R7C_1,1,6RXU_C2,0.4965578615665436,0.13631999492645264,230\n7R7C_1,2,6Z1P_Aa,0.4864204227924347,0.14741000533103943,278\n7R7C_1,3,2IL9_M,0.4777876138687134,0.18057000637054443,142\n7R7C_1,4,4Y1O_B,0.4773479998111725,0.1731799989938736,275\n7R7C_1,5,4ERJ_A,0.4602805972099304,0.18686999380588531,161\n7OQE_2,1,6D8N_B,0.5078017711639404,0.17771999537944794,159\n7OQE_2,2,6RXX_C2,0.4835830628871918,0.15563000738620758,232\n7OQE_2,3,5X2G_B,0.4731370806694031,0.1627800017595291,93\n7OQE_2,4,2LKR_A,0.46498772501945496,0.18703000247478485,111\n7OQE_2,5,2IL9_M,0.4503892660140991,0.16923999786376953,142\n4CXG_1,1,3J0O_h,0.5731625556945801,0.6255499720573425,111\n4CXG_1,2,4GXY_A,0.5170513391494751,0.19766999781131744,172\n4CXG_1,3,4GMA_Z,0.4933503568172455,0.2616899907588959,210\n4CXG_1,4,4V8Y_CN,0.4779529869556427,0.21462999284267426,87\n4CXG_1,5,4MGN_A,0.45837125182151794,0.20262999832630157,86\n5ZWO_H,1,6D8O_B,0.4890313744544983,0.18242000043392181,158\n5ZWO_H,2,6AZ3_8,0.4737497866153717,0.16516000032424927,118\n5ZWO_H,3,5T5H_C,0.46756067872047424,0.13989000022411346,169\n5ZWO_H,4,5T2A_G,0.46394968032836914,0.185479998588562,183\n5ZWO_H,5,6D6V_B,0.45374804735183716,0.14470000565052032,159\n5ZWM_H,1,4V8M_BH,0.49514275789260864,0.1551000028848648,135\n5ZWM_H,2,6D8M_A,0.47584646940231323,0.2054699957370758,159\n5ZWM_H,3,4V7H_B4,0.47479507327079773,0.13749000430107117,157\n5ZWM_H,4,3J16_J,0.4740990102291107,0.10982999950647354,233\n5ZWM_H,5,5U4J_a,0.460708349943161,0.16432000696659088,299\n1HWQ_A,1,1EBR_A,0.5971483588218689,0.1427299976348877,30\n1HWQ_A,2,1E4P_A,0.5755133032798767,0.16877999901771545,24\n1HWQ_A,3,1FQZ_A,0.5306622982025146,0.16888999938964844,27\n1HWQ_A,4,1B36_A,0.5187054872512817,0.1672700047492981,38\n1HWQ_A,5,1F6X_A,0.5105607509613037,0.1706099957227707,27\n9FI8_hG,1,3NKB_B,0.5144022107124329,0.1590999960899353,64\n9FI8_hG,2,6TF3_A,0.4930410087108612,0.1623300015926361,52\n9FI8_hG,3,3LA5_A,0.49148330092430115,0.153889998793602,71\n9FI8_hG,4,7D7V_A,0.4800683856010437,0.16176000237464905,57\n9FI8_hG,5,5DUN_A,0.47176313400268555,0.14393000304698944,54\n5LYU_B,1,1EKZ_B,0.5709564089775085,0.1912900060415268,30\n5LYU_B,2,1ZC5_A,0.5562132596969604,0.40658000111579895,41\n5LYU_B,3,4PDB_I,0.5498316884040833,0.32238999009132385,38\n5LYU_B,4,2HUA_A,0.5386911630630493,0.21330000460147858,40\n5LYU_B,5,5SWD_B,0.4852063059806824,0.3010300099849701,71\n7T1N_A,1,6LAX_B,0.5645479559898376,0.3187600076198578,55\n7T1N_A,2,2N3O_B,0.5528972744941711,0.2948800027370453,23\n7T1N_A,3,7AQC_T,0.4983936846256256,0.29346001148223877,76\n7T1N_A,4,6VAR_A,0.49472475051879883,0.19481000304222107,61\n7T1N_A,5,2KHY_A,0.48856016993522644,0.1675100028514862,38\n8Q7Z_V,1,8B2L_i2,1.019058108329773,0.7048900127410889,76\n8Q7Z_V,2,2IY5_T,0.981589674949646,0.4304099977016449,76\n8Q7Z_V,3,1I9V_A,0.9455955624580383,0.6482099890708923,76\n8Q7Z_V,4,4V6U_A0,0.8505604863166809,0.5982499718666077,76\n8Q7Z_V,5,8FMW_X,0.7992488741874695,0.6471400260925293,76\n8G8Z_R,1,8HB3_B,0.5976938605308533,0.2305700033903122,31\n8G8Z_R,2,7REX_B,0.5321084856987,0.31321001052856445,34\n8G8Z_R,3,7WIE_V,0.5070286989212036,0.18136000633239746,50\n8G8Z_R,4,1TOB_A,0.48435869812965393,0.22468000650405884,27\n8G8Z_R,5,2N4L_A,0.46241170167922974,0.16237999498844147,53\n6B3K_R,1,5OB3_A,0.7915492653846741,0.4558599889278412,69\n6B3K_R,2,4BY9_B,0.5124534368515015,0.13973000645637512,72\n6B3K_R,3,3LA5_A,0.5057066679000854,0.2535899877548218,71\n6B3K_R,4,3KTV_C,0.5053947567939758,0.3242500126361847,108\n6B3K_R,5,2HW8_B,0.48497140407562256,0.2320300042629242,36\n8G4W_R,1,8HB1_B,0.6135911345481873,0.24476000666618347,30\n8G4W_R,2,7REX_B,0.5094757080078125,0.3136900067329407,34\n8G4W_R,3,7WIE_V,0.49046963453292847,0.17655999958515167,50\n8G4W_R,4,1TOB_A,0.47524845600128174,0.22694000601768494,27\n8G4W_R,5,2N4L_A,0.4694994390010834,0.1764799952507019,53\n4UE4_A,1,3JAJ_4,0.5169808268547058,0.260019987821579,206\n4UE4_A,2,2RKJ_O,0.48827165365219116,0.12636999785900116,246\n4UE4_A,3,4FAX_A,0.478157103061676,0.18881000578403473,394\n4UE4_A,4,4FAU_A,0.4753572642803192,0.18393999338150024,398\n4UE4_A,5,3BWP_A,0.47033217549324036,0.16857999563217163,412\n2N3R_A,1,1FMN_A,0.6010513305664062,0.187950000166893,35\n2N3R_A,2,1WZ2_D,0.5450745224952698,0.18693000078201294,88\n2N3R_A,3,3IZZ_A,0.5418443083763123,0.17365999519824982,59\n2N3R_A,4,3OXB_B,0.501708447933197,0.17964999377727509,88\n2N3R_A,5,2LA5_A,0.45454296469688416,0.21884000301361084,36\n2NBZ_A,1,1N8X_A,0.6332802772521973,0.2729800045490265,36\n2NBZ_A,2,1G70_A,0.5827494859695435,0.24698999524116516,32\n2NBZ_A,3,3SNP_D,0.5385350584983826,0.28505000472068787,30\n2NBZ_A,4,1NBR_A,0.5278040766716003,0.2531700134277344,29\n2NBZ_A,5,1TXS_A,0.5068462491035461,0.24256999790668488,38\n6ZDQ_C,1,6M0W_B,0.5303401350975037,0.256850004196167,72\n6ZDQ_C,2,4QJD_H,0.5163471698760986,0.16211000084877014,47\n6ZDQ_C,3,6HAG_A,0.5146037340164185,0.20531000196933746,43\n6ZDQ_C,4,7D81_A,0.5078721642494202,0.22664999961853027,50\n6ZDQ_C,5,2N4L_A,0.5029029250144958,0.2691099941730499,53\n", "sc": "target_id,rank,template,john_score,tm_to_query,template_len\n8FCS_A,1,2L3J_B,0.4392890930175781,0.5347099900245667,71\n8FCS_A,2,4UE5_A,0.0,0.34797999262809753,299\n8FCS_A,3,5WLC_L0,0.0,0.4199100136756897,488\n8FCS_A,4,6ZQC_D2,0.0,0.454259991645813,446\n8FCS_A,5,3IZD_A,0.0,0.6464599967002869,151\n7PWG_3,1,6ZJ3_LO,0.8815433979034424,0.8997200131416321,120\n7PWG_3,2,6QZP_L7,0.7519109845161438,0.9099699854850769,120\n7PWG_3,3,4V6X_A7,0.7498349547386169,0.8990499973297119,121\n7PWG_3,4,4V8P_C3,0.7563340067863464,0.9072499871253967,120\n7PWG_3,5,7QEP_2,0.7238881587982178,0.9237099885940552,119\n4QI2_E,1,2L3J_B,0.0,0.26853999495506287,71\n4QI2_E,2,2L3C_B,0.2514559328556061,0.25279000401496887,34\n4QI2_E,3,4PLX_C,0.0,0.2863300144672394,76\n4QI2_E,4,1GID_A,0.0,0.18849000334739685,158\n4QI2_E,5,2QUS_A,0.0,0.2685199975967407,69\n4L8H_R,1,2L3J_B,0.0,0.4186600148677826,71\n4L8H_R,2,2L3C_B,0.2003922164440155,0.3239099979400635,34\n4L8H_R,3,2EZ6_C,0.3395136296749115,0.40762999653816223,28\n4L8H_R,4,1HR2_A,0.0,0.3669799864292145,158\n4L8H_R,5,1L8V_A,0.0,0.3615899980068207,157\n8TPU_AC,1,6FT6_2,0.7498617768287659,0.8281599879264832,162\n8TPU_AC,2,6I7O_YS,0.7330986261367798,0.7993900179862976,157\n8TPU_AC,3,7R81_C1,0.7071049213409424,0.8171799778938293,158\n8TPU_AC,4,8JIV_Ac,0.6655272245407104,0.812749981880188,158\n8TPU_AC,5,7Q0F_4,0.7091560363769531,0.8069900274276733,158\n6GB2_BB,1,1I9V_A,0.4988321363925934,0.4439600110054016,76\n6GB2_BB,2,3WFR_A,0.49157485365867615,0.3947499990463257,74\n6GB2_BB,3,3WC2_P,0.4570079743862152,0.5102499723434448,76\n6GB2_BB,4,1QU3_T,0.5450966954231262,0.5097100138664246,75\n6GB2_BB,5,5KCS_1x,0.5554997324943542,0.3831300139427185,77\n3B4A_B,1,2NZ4_Q,0.5805286169052124,0.6774299740791321,141\n3B4A_B,2,1U9S_A,0.4777750074863434,0.24627000093460083,161\n3B4A_B,3,1X8W_C,0.0,0.27156999707221985,237\n3B4A_B,4,1X8W_D,0.0,0.2782500088214874,247\n3B4A_B,5,1GRZ_B,0.0,0.30375000834465027,247\n8ZDR_A,1,5X2G_B,0.0,0.325219988822937,93\n8ZDR_A,2,8X5V_B,0.5820350646972656,0.25418999791145325,110\n8ZDR_A,3,8HNW_B,0.47228002548217773,0.3384000062942505,128\n8ZDR_A,4,6JDV_B,0.45213595032691956,0.4403499960899353,147\n8ZDR_A,5,4OO8_E,0.5692644715309143,0.23186999559402466,98\n6ZP4_1,1,6FRK_2,0.5772097706794739,0.6462600231170654,76\n6ZP4_1,2,6R6G_2,0.8529285788536072,0.6555200219154358,75\n6ZP4_1,3,6I7O_n,0.5078761577606201,0.6223300099372864,76\n6ZP4_1,4,5H5U_5,0.8208831548690796,0.5619099736213684,76\n6ZP4_1,5,6R5Q_2,0.806083619594574,0.6413400173187256,76\n8FRU_3,1,6ZJ3_LO,0.8751635551452637,0.8931499719619751,120\n8FRU_3,2,6QZP_L7,0.7425915598869324,0.9051399827003479,120\n8FRU_3,3,4V6X_A7,0.7577376961708069,0.8952400088310242,121\n8FRU_3,4,6RM3_L70,0.6831712126731873,0.9077799916267395,119\n8FRU_3,5,7OYB_71,0.7538732290267944,0.8962799906730652,120\n3FU2_C,1,1QA6_D,0.33998215198516846,0.21570000052452087,58\n3FU2_C,2,1GID_A,0.0,0.19383999705314636,158\n3FU2_C,3,2EZ6_C,0.3407672941684723,0.18754999339580536,28\n3FU2_C,4,1X8W_D,0.0,0.20110000669956207,247\n3FU2_C,5,3DIR_A,0.0,0.23848000168800354,174\n8BRM_LE,1,6ZJ3_LO,0.8422530889511108,0.9353600144386292,120\n8BRM_LE,2,4V6X_A7,0.7465735673904419,0.9093000292778015,121\n8BRM_LE,3,6QZP_L7,0.732528567314148,0.9332799911499023,120\n8BRM_LE,4,7OYB_71,0.7501031160354614,0.9451000094413757,120\n8BRM_LE,5,6AZ3_8,0.7817469239234924,0.9437400102615356,118\n8JIV_Ab,1,6ZU5_L70,0.8459513783454895,0.9242200255393982,119\n8JIV_Ab,2,6QZP_L7,0.8218551874160767,0.9653800129890442,120\n8JIV_Ab,3,8P60_K70,0.781343400478363,0.919189989566803,119\n8JIV_Ab,4,4V6X_A7,0.8197453022003174,0.9311100244522095,121\n8JIV_Ab,5,7OYB_71,0.7850447297096252,0.9506800174713135,120\n4Q9R_R,1,1GRZ_B,0.0,0.3189699947834015,247\n4Q9R_R,2,1GID_A,0.0,0.3292199969291687,158\n4Q9R_R,3,4FAU_A,0.0,0.355569988489151,398\n4Q9R_R,4,3DIR_A,0.0,0.2791700065135956,174\n4Q9R_R,5,1X8W_C,0.0,0.28112998604774475,237\n1TJZ_A,1,1HQ1_B,0.4805951714515686,0.20572000741958618,49\n1TJZ_A,2,1K5I_A,0.3963228166103363,0.18095999956130981,23\n1TJZ_A,3,1K6G_A,0.4434996247291565,0.17987999320030212,22\n1TJZ_A,4,1MT4_A,0.5710991621017456,0.1907700002193451,24\n1TJZ_A,5,1L1W_A,0.49801865220069885,0.18603000044822693,29\n6K0B_Y,1,6AHR_A,0.4949192404747009,0.5969200134277344,341\n6K0B_Y,2,4UE5_A,0.49887576699256897,0.20353999733924866,299\n6K0B_Y,3,5J02_A,0.475181519985199,0.21491999924182892,418\n6K0B_Y,4,4FAU_A,0.45369666814804077,0.21092000603675842,398\n6K0B_Y,5,6FRK_1,0.49886634945869446,0.1941000074148178,299\n9DTR_I,1,8TJX_N,0.0,0.19797000288963318,440\n9DTR_I,2,7XD3_N,0.0,0.1669600009918213,426\n9DTR_I,3,7UVT_A,0.0,0.23124000430107117,387\n9DTR_I,4,2KUW_A,0.544826090335846,0.198730006814003,48\n9DTR_I,5,7R6M_A,0.0,0.20833000540733337,396\n1A9N_Q,1,1GID_A,0.0,0.3460499942302704,158\n1A9N_Q,2,1GTR_B,0.0,0.31746000051498413,74\n1A9N_Q,3,3TRA_A,0.0,0.3132300078868866,75\n1A9N_Q,4,1A51_A,0.393819659948349,0.1712000072002411,41\n1A9N_Q,5,1RMN_A,0.26609158515930176,0.2315800040960312,49\n5JEA_R,1,3W1K_G,0.0,0.1502400040626526,95\n5JEA_R,2,2ZNI_D,0.0,0.17013999819755554,72\n5JEA_R,3,3WC2_P,0.0,0.14199000597000122,76\n5JEA_R,4,4MGN_B,0.0,0.15470999479293823,75\n5JEA_R,5,4X4N_D,0.26122695207595825,0.19798000156879425,32\n7UCJ_2,1,6R6G_2,0.8145121335983276,0.9179400205612183,75\n7UCJ_2,2,7ASE_1,1.037056803703308,0.6786100268363953,75\n7UCJ_2,3,6WOO_3,0.888321578502655,0.6367700099945068,76\n7UCJ_2,4,7NHN_D,0.7587748169898987,0.6707599759101868,77\n7UCJ_2,5,5H5U_5,0.8016601204872131,0.7866700291633606,76\n4WJ3_Q,1,1I9V_A,0.6930697560310364,0.6754500269889832,76\n4WJ3_Q,2,4V7B_AV,0.619759202003479,0.5981299877166748,77\n4WJ3_Q,3,4V6U_A0,0.8927757143974304,0.5362200140953064,76\n4WJ3_Q,4,4V51_CV,0.6447296142578125,0.5803999900817871,77\n4WJ3_Q,5,3WFQ_B,0.7955414652824402,0.6630499958992004,73\n7QR4_B,1,1VC5_B,0.6545618176460266,0.3857100009918213,76\n7QR4_B,2,1VC6_B,0.6315386295318604,0.3946700096130371,76\n7QR4_B,3,2OIH_B,0.5901573300361633,0.37957000732421875,75\n7QR4_B,4,7D7V_A,0.5100263953208923,0.3480199873447418,57\n7QR4_B,5,3HHN_C,0.0,0.31942999362945557,137\n6KYV_G,1,2NUE_C,0.47782450914382935,0.45629000663757324,46\n6KYV_G,2,2N3O_B,0.37224018573760986,0.4324299991130829,23\n6KYV_G,3,4X4N_D,0.4174962639808655,0.4693300127983093,32\n6KYV_G,4,2LWK_A,0.5903187990188599,0.38694998621940613,32\n6KYV_G,5,3IZD_A,0.0,0.3448599874973297,151\n7NWW_z,1,6I7O_n,0.5179697871208191,0.6880000233650208,76\n7NWW_z,2,7O80_AT,0.5669676661491394,0.7131199836730957,86\n7NWW_z,3,6Z6M_CC,0.6222190856933594,0.642989993095398,85\n7NWW_z,4,6R7Q_3,0.4771892726421356,0.558929979801178,75\n7NWW_z,5,6R84_B,0.5322701334953308,0.6309099793434143,76\n1K6H_A,1,1HR2_A,0.0,0.3891499936580658,158\n1K6H_A,2,1GID_A,0.0,0.34492000937461853,158\n1K6H_A,3,1EFW_C,0.0,0.2794800102710724,73\n1K6H_A,4,1FFK_9,0.0,0.24650000035762787,122\n1K6H_A,5,1C0A_B,0.0,0.2764799892902374,77\n8DC2_B,1,2N4L_A,0.49283432960510254,0.23950999975204468,53\n8DC2_B,2,2L3J_B,0.3884199559688568,0.2708899974822998,71\n8DC2_B,3,8DFV_E,0.47159531712532043,0.2643199861049652,60\n8DC2_B,4,6JDV_B,0.0,0.274150013923645,147\n8DC2_B,5,1FOQ_E,0.0,0.26649999618530273,120\n9EOW_A,1,1YSV_A,0.4059413969516754,0.1810300052165985,27\n9EOW_A,2,2L3C_B,0.44149717688560486,0.21112999320030212,34\n9EOW_A,3,2N3O_B,0.6154413819313049,0.18133999407291412,23\n9EOW_A,4,8DVS_B,0.32728111743927,0.19665999710559845,26\n9EOW_A,5,2EZ6_C,0.25422024726867676,0.18628999590873718,28\n1ZBH_E,1,1ZC5_A,0.22716820240020752,0.29093998670578003,41\n1ZBH_E,2,1WSU_F,0.2666701674461365,0.29488998651504517,23\n1ZBH_E,3,1L9A_B,0.0,0.3513000011444092,128\n1ZBH_E,4,1MT4_A,0.25852879881858826,0.27167001366615295,24\n1ZBH_E,5,1L1W_A,0.35495805740356445,0.34922999143600464,29\n1FYP_A,1,1FFK_9,0.0,0.16514000296592712,122\n1FYP_A,2,3TRA_A,0.0,0.18232999742031097,75\n1FYP_A,3,1QU3_T,0.0,0.2210800051689148,75\n1FYP_A,4,1GRZ_B,0.0,0.17001000046730042,247\n1FYP_A,5,1EFW_C,0.0,0.2082500010728836,73\n8SQJ_O,1,8BTZ_A,0.0,0.3440600037574768,238\n8SQJ_O,2,6K0B_V,0.0,0.29232001304626465,83\n8SQJ_O,3,8ANY_Ax,0.0,0.3345699906349182,70\n8SQJ_O,4,2L3J_B,0.0,0.3616099953651428,71\n8SQJ_O,5,2N4L_A,0.0,0.29951998591423035,53\n7KUB_A,1,2J28_8,0.5842832326889038,0.3951700031757355,74\n7KUB_A,2,4UE5_A,0.0,0.4095200002193451,299\n7KUB_A,3,2PXQ_B,0.5166897177696228,0.35554999113082886,49\n7KUB_A,4,2PXT_B,0.5325890779495239,0.3612099885940552,49\n7KUB_A,5,6ZJ3_LD,0.0,0.3505299985408783,116\n7DCO_H,1,2LKR_A,0.5309372544288635,0.17944000661373138,111\n7DCO_H,2,6JDV_B,0.5023421049118042,0.15914000570774078,147\n7DCO_H,3,6WLN_A,0.0,0.18371999263763428,349\n7DCO_H,4,5ZWO_B,0.4859465956687927,0.15689000487327576,214\n7DCO_H,5,5WLC_L0,0.0,0.17100000381469727,488\n6EXN_I,1,2L3J_B,0.3663542866706848,0.23242999613285065,71\n6EXN_I,2,2KUU_A,0.6061076521873474,0.19238999485969543,48\n6EXN_I,3,5X2G_B,0.3080405294895172,0.2473900020122528,93\n6EXN_I,4,2N4L_A,0.4172230660915375,0.21585999429225922,53\n6EXN_I,5,2KUW_A,0.5510149598121643,0.20396000146865845,48\n9AUF_B,1,8T7S_B,0.6123781204223633,0.3048500120639801,98\n9AUF_B,2,8YE9_C,0.5985211730003357,0.2504099905490875,98\n9AUF_B,3,8T6T_B,0.567989706993103,0.2846600115299225,95\n9AUF_B,4,6O0X_B,0.5643712878227234,0.30417001247406006,102\n9AUF_B,5,7S4U_B,0.5848472118377686,0.27742999792099,97\n2KX8_A,1,2NUE_C,0.5544738173484802,0.4653100073337555,46\n2KX8_A,2,1L9A_B,0.0,0.3753199875354767,128\n2KX8_A,3,1ZC5_A,0.4009022116661072,0.28459998965263367,41\n2KX8_A,4,1L1W_A,0.32143890857696533,0.29934000968933105,29\n2KX8_A,5,1LNG_B,0.3023884892463684,0.3445500135421753,97\n2OM7_C,1,1YSH_B,0.4881948232650757,0.482479989528656,101\n2OM7_C,2,1X8W_C,0.0,0.3245899975299835,237\n2OM7_C,3,1GRZ_B,0.0,0.3497900068759918,247\n2OM7_C,4,2GO5_A,0.4600723087787628,0.3239299952983856,127\n2OM7_C,5,1L9A_B,0.4789029657840729,0.43759000301361084,128\n2NOQ_B,1,1Z43_A,0.47134652733802795,0.26914000511169434,101\n2NOQ_B,2,1LNG_B,0.42269256711006165,0.3179999887943268,97\n2NOQ_B,3,1L9A_B,0.0,0.28395000100135803,128\n2NOQ_B,4,1ZC5_A,0.35268929600715637,0.26493000984191895,41\n2NOQ_B,5,1X8W_D,0.0,0.25780001282691956,247\n2H0S_B,1,1GRZ_B,0.0,0.30331000685691833,247\n2H0S_B,2,1U9S_A,0.4795900881290436,0.29107001423835754,161\n2H0S_B,3,1NBS_B,0.46618834137916565,0.257779985666275,155\n2H0S_B,4,1X8W_C,0.0,0.2860400080680847,237\n2H0S_B,5,1X8W_D,0.0,0.28766000270843506,247\n7KI3_B,1,2N4L_A,0.30363771319389343,0.20757000148296356,53\n7KI3_B,2,6WLJ_A,0.0,0.1851000040769577,130\n7KI3_B,3,2N3O_B,0.3965716063976288,0.1941000074148178,23\n7KI3_B,4,6W6V_A,0.0,0.21995000541210175,340\n7KI3_B,5,7JNH_B,0.0,0.1876000016927719,86\n2NC0_A,1,2NUE_C,0.4049015939235687,0.2612699866294861,46\n2NC0_A,2,1WSU_F,0.385026752948761,0.25766000151634216,23\n2NC0_A,3,3V7E_C,0.0,0.3106299936771393,126\n2NC0_A,4,4X4N_D,0.4382639527320862,0.2682799994945526,32\n2NC0_A,5,4K27_U,0.4182494878768921,0.30000001192092896,55\n1J2B_D,1,1I9V_A,0.6221505403518677,0.3399899899959564,76\n1J2B_D,2,1EXD_B,0.5317097306251526,0.3583199977874756,73\n1J2B_D,3,1G59_D,0.820945680141449,0.3503200113773346,75\n1J2B_D,4,1QU3_T,0.819932222366333,0.352400004863739,75\n1J2B_D,5,1EUY_B,0.5124092698097229,0.3547999858856201,74\n2N6W_A,1,2L3J_B,0.47343677282333374,0.28255999088287354,71\n2N6W_A,2,3SLQ_B,0.40545815229415894,0.2347099930047989,68\n2N6W_A,3,3NDB_M,0.0,0.37299999594688416,136\n2N6W_A,4,3SKW_A,0.41767627000808716,0.24722999334335327,66\n2N6W_A,5,2N4L_A,0.4865879416465759,0.2598299980163574,53\n7QR3_D,1,1VC5_B,0.6548119783401489,0.35199999809265137,76\n7QR3_D,2,1VC6_B,0.631740152835846,0.3689599931240082,76\n7QR3_D,3,2OIH_B,0.5903882384300232,0.37501001358032227,75\n7QR3_D,4,7D7V_A,0.5103345513343811,0.34286999702453613,57\n7QR3_D,5,3HHN_C,0.0,0.31977999210357666,137\n6G90_2,1,5J02_A,0.0,0.17689000070095062,418\n6G90_2,2,1GID_A,0.502692461013794,0.19902999699115753,158\n6G90_2,3,6D8N_B,0.5107060074806213,0.1989399939775467,159\n6G90_2,4,4FB0_A,0.0,0.22392000257968903,393\n6G90_2,5,4FAX_A,0.0,0.16785000264644623,394\n3IZZ_D,1,1YSH_B,0.0,0.17364999651908875,101\n3IZZ_D,2,1L9A_B,0.0,0.20115000009536743,128\n3IZZ_D,3,3DIR_A,0.0,0.22554999589920044,174\n3IZZ_D,4,3K0J_E,0.4582112431526184,0.14122000336647034,87\n3IZZ_D,5,2L3J_B,0.34048712253570557,0.19307999312877655,71\n7ABI_2,1,5WLC_L0,0.0,0.2245199978351593,488\n7ABI_2,2,6ZQC_D2,0.0,0.185589998960495,446\n7ABI_2,3,6T3S_A,0.0,0.188060000538826,398\n7ABI_2,4,3BWP_A,0.0,0.15654000639915466,412\n7ABI_2,5,6LQQ_5A,0.0,0.18915000557899475,375\n1I6U_C,1,1QU3_T,0.38039785623550415,0.31742000579833984,75\n1I6U_C,2,1EFW_C,0.4290325343608856,0.26976001262664795,73\n1I6U_C,3,1C0A_B,0.40810710191726685,0.30469000339508057,77\n1I6U_C,4,1FFK_9,0.0,0.1714099943637848,122\n1I6U_C,5,1GRZ_B,0.0,0.26688000559806824,247\n7P0V_B,1,2N3O_B,0.5263919830322266,0.2768099904060364,23\n7P0V_B,2,2NUE_C,0.6166113018989563,0.27090999484062195,46\n7P0V_B,3,4X4N_D,0.3778357207775116,0.2795200049877167,32\n7P0V_B,4,2GIP_A,0.38216638565063477,0.2660599946975708,28\n7P0V_B,5,1L1W_A,0.383038729429245,0.2814300060272217,29\n7B5K_z,1,6R6G_2,0.49744945764541626,0.5999000072479248,75\n7B5K_z,2,5H5U_5,0.6994510889053345,0.6287099719047546,76\n7B5K_z,3,6GZ4_Bw,0.7029845714569092,0.612030029296875,76\n7B5K_z,4,6R7Q_3,0.6388727426528931,0.614109992980957,75\n7B5K_z,5,7NHM_D,0.673737645149231,0.6414999961853027,77\n1IVS_C,1,1I9V_A,0.6552427411079407,0.7184699773788452,76\n1IVS_C,2,1QU3_T,0.7843254804611206,0.6213799715042114,75\n1IVS_C,3,1EXD_B,0.6700018644332886,0.5486400127410889,73\n1IVS_C,4,1EUY_B,0.6013414263725281,0.5598300099372864,74\n1IVS_C,5,1GTR_B,0.6298296451568604,0.547730028629303,74\n6TPQ_V,1,4V8A_AB,0.8368762135505676,0.8087499737739563,122\n6TPQ_V,2,7JQL_1B,0.835388720035553,0.8074600100517273,121\n6TPQ_V,3,4V6G_BB,0.8432689905166626,0.8164200186729431,122\n6TPQ_V,4,5V8I_1B,0.8407463431358337,0.8128100037574768,120\n6TPQ_V,5,6S0Z_B,0.9306237101554871,0.857230007648468,114\n4QEI_C,1,4V6U_A0,0.6055414080619812,0.6660100221633911,76\n4QEI_C,2,4JXZ_B,0.5107430219650269,0.5865600109100342,75\n4QEI_C,3,1EXD_B,0.5418819189071655,0.6150699853897095,73\n4QEI_C,4,4MGN_B,0.6417554616928101,0.6599299907684326,75\n4QEI_C,5,1EUY_B,0.5791762471199036,0.6280400156974792,74\n2JPP_D,1,1ZC5_A,0.3743787407875061,0.3133600056171417,41\n2JPP_D,2,1K5I_A,0.42045697569847107,0.3580299913883209,23\n2JPP_D,3,1L1W_A,0.3944026529788971,0.32653000950813293,29\n2JPP_D,4,1K6G_A,0.40159112215042114,0.27722999453544617,22\n2JPP_D,5,2PXU_B,0.39397355914115906,0.32128000259399414,49\n2AU4_A,1,1L9A_B,0.0,0.2064100056886673,128\n2AU4_A,2,1ZC5_A,0.3714239001274109,0.18841999769210815,41\n2AU4_A,3,1P5M_A,0.4204554855823517,0.15123000741004944,55\n2AU4_A,4,1U63_B,0.4384744167327881,0.17218999564647675,49\n2AU4_A,5,1Z43_A,0.3280985355377197,0.20631000399589539,101\n6G7Z_A,1,6D8M_A,0.44112855195999146,0.24806000292301178,159\n6G7Z_A,2,4UE5_A,0.0,0.197270005941391,299\n6G7Z_A,3,2R8S_R,0.4328792989253998,0.23850999772548676,159\n6G7Z_A,4,1X8W_C,0.0,0.26771000027656555,237\n6G7Z_A,5,1X8W_D,0.0,0.2916400134563446,247\n8UZB_B,1,8HUD_B,0.5385209918022156,0.5186100006103516,75\n8UZB_B,2,5CZZ_B,0.4798329472541809,0.5243099927902222,73\n8UZB_B,3,7ENR_B,0.4373326003551483,0.4715900123119354,98\n8UZB_B,4,5X2G_B,0.4989112615585327,0.5310199856758118,93\n8UZB_B,5,6JDQ_B,0.5087900161743164,0.651639997959137,135\n7QIZ_5,1,6ZU5_L70,0.8671009540557861,0.9328100085258484,119\n7QIZ_5,2,6QZP_L7,0.8848931193351746,0.9660099744796753,120\n7QIZ_5,3,4V6X_A7,0.86667400598526,0.9313200116157532,121\n7QIZ_5,4,7OYB_71,0.8501959443092346,0.9463800191879272,120\n7QIZ_5,5,7R81_B1,0.7886555194854736,0.9512400031089783,120\n3IZZ_E,1,1YSH_B,0.47502702474594116,0.42566999793052673,101\n3IZZ_E,2,2XXA_F,0.44434839487075806,0.4256100058555603,106\n3IZZ_E,3,3BWP_A,0.0,0.2894900143146515,412\n3IZZ_E,4,3Q1R_B,0.0,0.3072099983692169,347\n3IZZ_E,5,3IZD_A,0.45516401529312134,0.439520001411438,151\n1D6K_B,1,1A51_A,0.9092149138450623,0.2758899927139282,41\n1D6K_B,2,1GID_A,0.0,0.19607000052928925,158\n1D6K_B,3,1QU3_T,0.35829323530197144,0.2257000058889389,75\n1D6K_B,4,3TRA_A,0.37383052706718445,0.17147000133991241,75\n1D6K_B,5,486D_A,0.3589187562465668,0.1723400056362152,74\n1EC6_D,1,1GID_A,0.0,0.2523300051689148,158\n1EC6_D,2,1GRZ_B,0.0,0.24062000215053558,247\n1EC6_D,3,486D_C,0.0,0.2822299897670746,72\n1EC6_D,4,1GTR_B,0.0,0.3113099932670593,74\n1EC6_D,5,486D_A,0.0,0.2512800097465515,74\n2MQT_A,1,3IZD_A,0.0,0.41133999824523926,151\n2MQT_A,2,1QU3_T,0.48237642645835876,0.22327999770641327,75\n2MQT_A,3,1X8W_C,0.0,0.31266000866889954,237\n2MQT_A,4,3WQY_C,0.46299681067466736,0.27107998728752136,75\n2MQT_A,5,1JID_B,0.535535991191864,0.23566000163555145,29\n8K15_C,1,4FAX_A,0.6141144037246704,0.7321599721908569,394\n8K15_C,2,4E8V_A,0.6151808500289917,0.7358999848365784,393\n8K15_C,3,6T3R_A,0.6128024458885193,0.7376499772071838,390\n8K15_C,4,6T3K_A,0.6127734184265137,0.7393199801445007,390\n8K15_C,5,4DS6_A,0.6196483373641968,0.7335799932479858,422\n5WWR_D,1,3WC2_P,0.7157295346260071,0.7138699889183044,76\n5WWR_D,2,5LZV_2,0.5773875713348389,0.692080020904541,76\n5WWR_D,3,5AXM_P,0.7293190956115723,0.6430699825286865,75\n5WWR_D,4,5H5U_5,0.6063892245292664,0.5967100262641907,76\n5WWR_D,5,1I9V_A,0.7376477122306824,0.6488500237464905,76\n5LZD_x,1,2NUE_C,0.39099740982055664,0.16062000393867493,46\n5LZD_x,2,3IZD_A,0.0,0.13495999574661255,151\n5LZD_x,3,2GO5_A,0.0,0.1662299931049347,127\n5LZD_x,4,2N1Q_A,0.0,0.19901999831199646,155\n5LZD_x,5,2L3J_B,0.3622807562351227,0.16394999623298645,71\n4PKD_V,1,2NZ4_Q,0.0,0.3667199909687042,141\n4PKD_V,2,3HHN_C,0.0,0.35923001170158386,137\n4PKD_V,3,3G8T_Q,0.0,0.36952000856399536,141\n4PKD_V,4,2L3J_B,0.3939874768257141,0.31014999747276306,71\n4PKD_V,5,3R1H_C,0.0,0.3606500029563904,130\n6G7Z_B,1,4DS6_A,0.0,0.2746799886226654,422\n6G7Z_B,2,3BWP_A,0.0,0.3279699981212616,412\n6G7Z_B,3,4Y1M_B,0.0,0.29528000950813293,107\n6G7Z_B,4,5J02_A,0.0,0.3394300043582916,418\n6G7Z_B,5,1GID_A,0.0,0.3546999990940094,158\n1YNG_A,1,1L9A_B,0.0,0.30493998527526855,128\n1YNG_A,2,1GID_A,0.0,0.25494998693466187,158\n1YNG_A,3,1MT4_A,0.4452427923679352,0.25922998785972595,24\n1YNG_A,4,1K6G_A,0.3843167722225189,0.2773999869823456,22\n1YNG_A,5,1HR2_A,0.0,0.3035399913787842,158\n5MYJ_BB,1,3J5L_B,0.6670957207679749,0.8687700033187866,118\n5MYJ_BB,2,4V69_BA,0.6826139092445374,0.8619899749755859,117\n5MYJ_BB,3,5ND9_B,0.7171221971511841,0.8739200234413147,114\n5MYJ_BB,4,5MLC_B,0.6099246144294739,0.8753799796104431,121\n5MYJ_BB,5,4V6G_BB,0.6685658097267151,0.8694400191307068,122\n1ET4_B,1,1GRZ_B,0.0,0.12494999915361404,247\n1ET4_B,2,1GID_A,0.0,0.18276000022888184,158\n1ET4_B,3,1EXD_B,0.3443114757537842,0.18332000076770782,73\n1ET4_B,4,1GTR_B,0.34347301721572876,0.16362999379634857,74\n1ET4_B,5,1EUQ_B,0.35074976086616516,0.1727599948644638,72\n5XXB_4,1,4V8P_B2,0.8713057041168213,0.8896700143814087,154\n5XXB_4,2,3JCS_7,0.7151610851287842,0.816510021686554,171\n5XXB_4,3,4V6I_DB,0.9651229381561279,0.8043699860572815,158\n5XXB_4,4,4V8M_BC,0.7103340029716492,0.8403499722480774,169\n5XXB_4,5,5T5H_C,0.7416906356811523,0.7640900015830994,169\n7DD4_A,1,7JNH_B,0.38977161049842834,0.2571600079536438,86\n7DD4_A,2,7LYJ_A,0.34825947880744934,0.24984000623226166,66\n7DD4_A,3,6PMO_B,0.3698350191116333,0.2097499966621399,75\n7DD4_A,4,5WLC_L0,0.0,0.27691999077796936,488\n7DD4_A,5,2NUE_C,0.2907998263835907,0.23169000446796417,46\n1YNC_A,1,1GID_A,0.0,0.24839000403881073,158\n1YNC_A,2,1L9A_B,0.0,0.26256000995635986,128\n1YNC_A,3,1HR2_A,0.0,0.2946299910545349,158\n1YNC_A,4,1L8V_A,0.0,0.21653999388217926,157\n1YNC_A,5,1X8W_D,0.0,0.22481000423431396,247\n6TNN_V,1,6S0Z_B,0.9514539241790771,0.8859400153160095,114\n6TNN_V,2,7JQL_1B,0.8582989573478699,0.8125399947166443,121\n6TNN_V,3,3J5L_B,0.8882995843887329,0.8324599862098694,118\n6TNN_V,4,6SPD_B,0.8523577451705933,0.8774600028991699,116\n6TNN_V,5,5V8I_1B,0.8590144515037537,0.8300300240516663,120\n2N6S_A,1,2L3C_B,0.5371745228767395,0.38078001141548157,34\n2N6S_A,2,2NUE_C,0.315533846616745,0.3928599953651428,46\n2N6S_A,3,2L3J_B,0.4629172682762146,0.5363900065422058,71\n2N6S_A,4,3IZD_A,0.0,0.3726100027561188,151\n2N6S_A,5,2N4L_A,0.5511013269424438,0.4516200125217438,53\n5F9H_B,1,2L3J_B,0.0,0.42983999848365784,71\n5F9H_B,2,2N4L_A,0.3847535252571106,0.43136000633239746,53\n5F9H_B,3,1Y26_X,0.0,0.34836000204086304,71\n5F9H_B,4,4LX5_A,0.0,0.3526400029659271,71\n5F9H_B,5,2L3C_B,0.5627238154411316,0.4437499940395355,34\n2NC1_A,1,2L3J_B,0.3494158685207367,0.2887200117111206,71\n2NC1_A,2,3DIR_A,0.0,0.27191001176834106,174\n2NC1_A,3,4ERJ_A,0.0,0.25328999757766724,161\n2NC1_A,4,1EXD_B,0.5202405452728271,0.2260199934244156,73\n2NC1_A,5,4C4Q_N,0.0,0.2712799906730652,233\n8UBA_I,1,8BTZ_A,0.0,0.19797000288963318,238\n8UBA_I,2,6WLN_A,0.0,0.2294899970293045,349\n8UBA_I,3,4UE5_A,0.0,0.22914999723434448,299\n8UBA_I,4,6WLO_A,0.0,0.23120999336242676,338\n8UBA_I,5,7AFD_1,0.0,0.1757500022649765,453\n8QPP_Y,1,8A63_B,1.041507363319397,0.9427400231361389,114\n8QPP_Y,2,7NHN_B,1.0244742631912231,0.9269300103187561,114\n8QPP_Y,3,8CRX_b,0.8341560959815979,0.8884999752044678,120\n8QPP_Y,4,5V8I_1B,0.8849127888679504,0.8528100252151489,120\n8QPP_Y,5,3J5L_B,0.9018470048904419,0.8784199953079224,118\n2N6X_A,1,2NUE_C,0.36096981167793274,0.16356000304222107,46\n2N6X_A,2,2L2K_A,0.5282511115074158,0.18925000727176666,42\n2N6X_A,3,2L3J_B,0.41066810488700867,0.15831999480724335,71\n2N6X_A,4,2N4L_A,0.4186631739139557,0.15297000110149384,53\n2N6X_A,5,3IZD_A,0.0,0.1646600067615509,151\n1YSH_F,1,1Z43_A,0.0,0.22585999965667725,101\n1YSH_F,2,1LNG_B,0.0,0.29008999466896057,97\n1YSH_F,3,1GID_A,0.0,0.2633199989795685,158\n1YSH_F,4,1HR2_A,0.0,0.2625199854373932,158\n1YSH_F,5,1HMH_E,0.5552036762237549,0.20950999855995178,34\n1H3E_B,1,1GTR_B,0.5974891781806946,0.5368000268936157,74\n1H3E_B,2,1EUY_B,0.5535695552825928,0.5382900238037109,74\n1H3E_B,3,1QU3_T,0.57545006275177,0.551289975643158,75\n1H3E_B,4,1EXD_B,0.570258378982544,0.5346500277519226,73\n1H3E_B,5,1I9V_A,0.4931028485298157,0.6115599870681763,76\n5IEM_A,1,4UE5_A,0.0,0.272460013628006,299\n5IEM_A,2,3IZD_A,0.0,0.2998799979686737,151\n5IEM_A,3,3NDB_M,0.0,0.31981000304222107,136\n5IEM_A,4,1L9A_B,0.0,0.3114599883556366,128\n5IEM_A,5,2L94_A,0.4309813976287842,0.30250999331474304,45\n4V8M_BD,1,1FFK_9,0.5231403112411499,0.7689300179481506,122\n4V8M_BD,2,3CCV_9,0.5137668251991272,0.7737200260162354,122\n4V8M_BD,3,3J5L_B,0.4728735387325287,0.7061100006103516,118\n4V8M_BD,4,2ZJQ_Y,0.4551777243614197,0.7075700163841248,122\n4V8M_BD,5,1X8W_D,0.0,0.31286001205444336,247\n6F4H_B,1,2NUE_C,0.38637053966522217,0.3600600063800812,46\n6F4H_B,2,4X4N_D,0.48731815814971924,0.2904199957847595,32\n6F4H_B,3,3CUL_D,0.0,0.5322399735450745,92\n6F4H_B,4,1WSU_F,0.4526412785053253,0.31266000866889954,23\n6F4H_B,5,4YB1_R,0.0,0.478300005197525,91\n2MI0_B,1,2NUE_C,0.3844398558139801,0.25788000226020813,46\n2MI0_B,2,2L3J_B,0.0,0.31442999839782715,71\n2MI0_B,3,1K5I_A,0.3007083535194397,0.27118000388145447,23\n2MI0_B,4,1L1W_A,0.29781705141067505,0.2244199961423874,29\n2MI0_B,5,3DIR_A,0.0,0.2257000058889389,174\n7Q7Z_C,1,7JRT_A,0.0,0.2214599996805191,134\n7Q7Z_C,2,5ML7_A,0.0,0.2715199887752533,96\n7Q7Z_C,3,3HHN_C,0.0,0.2508000135421753,137\n7Q7Z_C,4,3R1H_C,0.0,0.2345999926328659,130\n7Q7Z_C,5,4FNJ_A,0.3058297634124756,0.19839000701904297,35\n4RUM_A,1,3NDB_M,0.4240746796131134,0.28158000111579895,136\n4RUM_A,2,3DHS_A,0.0,0.32767999172210693,268\n4RUM_A,3,1L9A_B,0.4758111238479614,0.31779998540878296,128\n4RUM_A,4,1U9S_A,0.0,0.2615399956703186,161\n4RUM_A,5,3Q1R_B,0.0,0.26096999645233154,347\n2J37_Z,1,1X8W_C,0.4831463098526001,0.16687999665737152,237\n2J37_Z,2,1GRZ_B,0.47056394815444946,0.17776000499725342,247\n2J37_Z,3,1X8W_D,0.47080761194229126,0.16238999366760254,247\n2J37_Z,4,1Y0Q_A,0.4715134799480438,0.17407000064849854,229\n2J37_Z,5,1GID_A,0.0,0.17475999891757965,158\n8RFJ_H,1,8YHA_C,0.5123183131217957,0.22427000105381012,61\n8RFJ_H,2,4U7U_X,0.5304294228553772,0.24073000252246857,61\n8RFJ_H,3,8CA7_A,0.0,0.14364999532699585,498\n8RFJ_H,4,8CGI_A,0.0,0.1400199979543686,457\n8RFJ_H,5,8TVZ_C,0.0,0.15951000154018402,363\n7OIA_z,1,7B5K_x,0.5831315517425537,0.5813900232315063,77\n7OIA_z,2,6UFM_A,0.5050132870674133,0.5659899711608887,77\n7OIA_z,3,1I9V_A,0.509890079498291,0.5624399781227112,76\n7OIA_z,4,5H5U_5,0.36689624190330505,0.5850099921226501,76\n7OIA_z,5,6R7Q_3,0.43205901980400085,0.5593600273132324,75\n7A5P_2,1,1GID_A,0.4873727262020111,0.1789799928665161,158\n7A5P_2,2,6WLN_A,0.0,0.1967500001192093,349\n7A5P_2,3,6D8O_B,0.4844532608985901,0.18910999596118927,158\n7A5P_2,4,6D8N_B,0.48590537905693054,0.18156999349594116,159\n7A5P_2,5,2LKR_A,0.42851030826568604,0.18362000584602356,111\n4C4W_D,1,2OIH_B,0.5556945204734802,0.3985300064086914,75\n4C4W_D,2,3HHN_C,0.0,0.35585999488830566,137\n4C4W_D,3,1VC6_B,0.5529987215995789,0.39656999707221985,76\n4C4W_D,4,2NUE_C,0.4369652569293976,0.2662000060081482,46\n4C4W_D,5,1VC5_B,0.5264676213264465,0.39169999957084656,76\n1BYJ_A,1,1GID_A,0.0,0.23806999623775482,158\n1BYJ_A,2,3TRA_A,0.0,0.24065999686717987,75\n1BYJ_A,3,1QU3_T,0.0,0.25130000710487366,75\n1BYJ_A,4,1HLX_A,0.5404874086380005,0.2267100065946579,20\n1BYJ_A,5,1GRZ_B,0.0,0.21412000060081482,247\n4V6P_AB,1,1I9V_A,0.6716474294662476,0.5744600296020508,76\n4V6P_AB,2,3TUP_T,0.7539068460464478,0.5434100031852722,76\n4V6P_AB,3,3WQY_C,0.6578848958015442,0.5436400175094604,75\n4V6P_AB,4,3WC2_P,0.6562934517860413,0.622160017490387,76\n4V6P_AB,5,3WFR_A,0.8310313820838928,0.5158600211143494,74\n5LJ3_I,1,2N4L_A,0.35210269689559937,0.11028999835252762,53\n5LJ3_I,2,4FAU_A,0.0,0.12780000269412994,398\n5LJ3_I,3,3BWP_A,0.0,0.13440999388694763,412\n5LJ3_I,4,1YSV_A,0.4697151482105255,0.12849000096321106,27\n5LJ3_I,5,4FAX_A,0.0,0.1222200021147728,394\n4V6X_BC,1,1I9V_A,0.5105154514312744,0.7786499857902527,76\n4V6X_BC,2,3WC2_P,0.49142029881477356,0.6821699738502502,76\n4V6X_BC,3,3WQY_C,0.6308276653289795,0.7059900164604187,75\n4V6X_BC,4,3TUP_T,0.5230843424797058,0.6112099885940552,76\n4V6X_BC,5,2CT8_C,0.6886593103408813,0.6602699756622314,74\n3J2C_O,1,1YSH_B,0.42323392629623413,0.2657800018787384,101\n3J2C_O,2,3BWP_A,0.0,0.24483999609947205,412\n3J2C_O,3,4FB0_A,0.0,0.28944000601768494,393\n3J2C_O,4,4E8V_A,0.0,0.2811799943447113,393\n3J2C_O,5,4DS6_A,0.0,0.25839000940322876,422\n6I9R_B,1,6R7Q_3,0.4920833110809326,0.34828999638557434,75\n6I9R_B,2,5H5U_5,0.38886138796806335,0.36142000555992126,76\n6I9R_B,3,3WC2_P,0.4243185520172119,0.4076400101184845,76\n6I9R_B,4,6SGC_23,0.46545612812042236,0.31911998987197876,76\n6I9R_B,5,3TUP_T,0.4174145460128784,0.3902699947357178,76\n8HIO_B,1,6T3N_A,0.0,0.20527000725269318,398\n8HIO_B,2,3BWP_A,0.0,0.19156000018119812,412\n8HIO_B,3,4FAU_A,0.0,0.248539999127388,398\n8HIO_B,4,4DS6_A,0.0,0.26423999667167664,422\n8HIO_B,5,4FAX_A,0.0,0.24702000617980957,394\n2N2O_A,1,2L3J_B,0.0,0.20232999324798584,71\n2N2O_A,2,2NUF_D,0.3131169080734253,0.17903000116348267,28\n2N2O_A,3,1L9A_B,0.0,0.20778000354766846,128\n2N2O_A,4,4Y1M_B,0.0,0.18267999589443207,107\n2N2O_A,5,1WSU_F,0.30715715885162354,0.17850999534130096,23\n4P8Z_A,1,1GRZ_B,0.4532608389854431,0.3216100037097931,247\n4P8Z_A,2,4GMA_Z,0.4791097939014435,0.2102999985218048,210\n4P8Z_A,3,4P3E_A,0.47737905383110046,0.1576099991798401,125\n4P8Z_A,4,4DS6_A,0.0,0.22447000443935394,422\n4P8Z_A,5,3BWP_A,0.0,0.2617799937725067,412\n7L49_E,1,1GRZ_B,0.0,0.24749000370502472,247\n7L49_E,2,1X8W_D,0.0,0.24137000739574432,247\n7L49_E,3,4DS6_A,0.0,0.2044599950313568,422\n7L49_E,4,2QBZ_X,0.522861123085022,0.20619000494480133,161\n7L49_E,5,1FOQ_E,0.47885170578956604,0.20500999689102173,120\n4KR3_C,1,4MGN_B,0.6896215677261353,0.6690700054168701,75\n4KR3_C,2,1EUY_B,0.6082540154457092,0.6565999984741211,74\n4KR3_C,3,3WC1_Q,0.6398470401763916,0.7496899962425232,75\n4KR3_C,4,1I9V_A,0.5883793234825134,0.5819200277328491,76\n4KR3_C,5,4JXZ_B,0.5427926182746887,0.6204699873924255,75\n8BTD_v,1,7ZUW_6,0.5481440424919128,0.5573999881744385,76\n8BTD_v,2,6R6G_2,0.7916362285614014,0.5489599704742432,75\n8BTD_v,3,6I7O_n,0.535667896270752,0.5586000084877014,76\n8BTD_v,4,5H5U_5,0.7993798851966858,0.5318700075149536,76\n8BTD_v,5,7ASE_1,1.027192234992981,0.49606001377105713,75\n9BZ1_B,1,4ZNP_B,0.6706870198249817,0.5642399787902832,73\n9BZ1_B,2,1GID_A,0.0,0.3564999997615814,158\n9BZ1_B,3,8TJV_A,0.0,0.3310999870300293,417\n9BZ1_B,4,7YG9_N,0.0,0.3608500063419342,393\n9BZ1_B,5,7EZ2_N,0.0,0.32736000418663025,392\n3DKN_F,1,2NUE_C,0.3645366132259369,0.2988699972629547,46\n3DKN_F,2,1MT4_A,0.3546147644519806,0.27928000688552856,24\n3DKN_F,3,1YSV_A,0.28708821535110474,0.25429001450538635,27\n3DKN_F,4,2NUF_D,0.27663007378578186,0.29368001222610474,28\n3DKN_F,5,1GID_A,0.0,0.24544000625610352,158\n3DKN_D,1,2NUE_C,0.24746201932430267,0.18876999616622925,46\n3DKN_D,2,2NUF_D,0.2554655969142914,0.16301000118255615,28\n3DKN_D,3,1WSU_F,0.4323216676712036,0.1959500014781952,23\n3DKN_D,4,1ZC5_A,0.23962265253067017,0.22562000155448914,41\n3DKN_D,5,1FOQ_E,0.0,0.2007800042629242,120\n6ZM5_B,1,5H5U_5,0.41117677092552185,0.43355000019073486,76\n6ZM5_B,2,6R7Q_3,0.5036382675170898,0.4427900016307831,75\n6ZM5_B,3,1I9V_A,0.4875427782535553,0.45364001393318176,76\n6ZM5_B,4,3WC2_P,0.46432656049728394,0.4820300042629242,76\n6ZM5_B,5,6GZ4_Bw,0.47035661339759827,0.4176599979400635,76\n8IPB_TB,1,6ZU5_L70,0.8356921076774597,0.9320799708366394,119\n8IPB_TB,2,8P60_K70,0.7644834518432617,0.8916400074958801,119\n8IPB_TB,3,6QZP_L7,0.8324438333511353,0.9619500041007996,120\n8IPB_TB,4,4V8P_C3,0.8407385349273682,0.9541699886322021,120\n8IPB_TB,5,7OYB_71,0.7958523035049438,0.9551600217819214,120\n4V6W_BC,1,1I9V_A,0.5460077524185181,0.7943599820137024,76\n4V6W_BC,2,3WC2_P,0.5269513130187988,0.7148299813270569,76\n4V6W_BC,3,2CT8_C,0.7061265110969543,0.681190013885498,74\n4V6W_BC,4,3WQY_C,0.581080436706543,0.7151399850845337,75\n4V6W_BC,5,2CSX_C,0.7033167481422424,0.688979983329773,75\n1MFK_A,1,1K5I_A,0.38793882727622986,0.25828999280929565,23\n1MFK_A,2,1LNG_B,0.0,0.23142999410629272,97\n1MFK_A,3,1K6G_A,0.48709985613822937,0.30755001306533813,22\n1MFK_A,4,1L1W_A,0.42746928334236145,0.29965001344680786,29\n1MFK_A,5,1HR2_A,0.0,0.27421998977661133,158\n6D12_C,1,2NUE_C,0.3584958016872406,0.29302000999450684,46\n6D12_C,2,3IZD_A,0.0,0.2915399968624115,151\n6D12_C,3,4UE5_A,0.0,0.2818700075149536,299\n6D12_C,4,2L94_A,0.36239364743232727,0.35958999395370483,45\n6D12_C,5,1ZC5_A,0.33347460627555847,0.2711299955844879,41\n2NBY_A,1,2L94_A,0.5125138759613037,0.228860005736351,45\n2NBY_A,2,4UE5_A,0.0,0.3121100068092346,299\n2NBY_A,3,2NUE_C,0.4158104360103607,0.3923499882221222,46\n2NBY_A,4,1ZC5_A,0.430896520614624,0.3323499858379364,41\n2NBY_A,5,1LNG_B,0.3679114580154419,0.344760000705719,97\n4QOZ_A,1,4TUX_C,0.931600034236908,0.46209999918937683,26\n4QOZ_A,2,1NYI_B,0.5693150758743286,0.1409900039434433,24\n4QOZ_A,3,1KKS_A,0.8811911344528198,0.32273998856544495,24\n4QOZ_A,4,2L3C_B,0.20789073407649994,0.21310999989509583,34\n4QOZ_A,5,4FNJ_A,0.33353134989738464,0.1968500018119812,35\n6SNJ_B,1,4X4N_D,0.2863687574863434,0.30235999822616577,32\n6SNJ_B,2,2NUE_C,0.4550723135471344,0.30757999420166016,46\n6SNJ_B,3,2L94_A,0.5613206624984741,0.3231300115585327,45\n6SNJ_B,4,1L1W_A,0.5557665824890137,0.3749200105667114,29\n6SNJ_B,5,1ZC5_A,0.44612494111061096,0.4211600124835968,41\n3J3V_B,1,1FFK_9,0.718981921672821,0.6977099776268005,122\n3J3V_B,2,3CCV_9,0.7181558609008789,0.700760006904602,122\n3J3V_B,3,2ZJQ_Y,0.6408331394195557,0.7914699912071228,122\n3J3V_B,4,1HR2_A,0.4437923729419708,0.28169000148773193,158\n3J3V_B,5,1GID_A,0.43840891122817993,0.2813799977302551,158\n4TS2_Y,1,2NUE_C,0.37305131554603577,0.19433000683784485,46\n4TS2_Y,2,2L3J_B,0.33355358242988586,0.194240003824234,71\n4TS2_Y,3,3IZD_A,0.0,0.16718000173568726,151\n4TS2_Y,4,4C4Q_N,0.0,0.18849000334739685,233\n4TS2_Y,5,4FAU_A,0.0,0.2254599928855896,398\n1U2A_A,1,1GID_A,0.0,0.3483799993991852,158\n1U2A_A,2,3TRA_A,0.0,0.25784000754356384,75\n1U2A_A,3,1GTR_B,0.0,0.21071000397205353,74\n1U2A_A,4,1HLX_A,0.33100396394729614,0.3037700057029724,20\n1U2A_A,5,1FMN_A,0.4134521782398224,0.23091000318527222,35\n5T5H_D,1,4V6X_A7,0.7972103357315063,0.9012600183486938,121\n5T5H_D,2,4U6F_3,0.6985672116279602,0.9002299904823303,121\n5T5H_D,3,4V8P_C3,0.7095708250999451,0.9312999844551086,120\n5T5H_D,4,3JCS_8,0.9777787327766418,0.9282199740409851,121\n5T5H_D,5,3CCV_9,0.539757490158081,0.8178600072860718,122\n2TPK_A,1,1GTR_B,0.3811807632446289,0.22883999347686768,74\n2TPK_A,2,3TRA_A,0.346019983291626,0.3216699957847595,75\n2TPK_A,3,1GID_A,0.0,0.2699500024318695,158\n2TPK_A,4,1HMH_E,0.40739181637763977,0.19277000427246094,34\n2TPK_A,5,1TOB_A,0.3035934567451477,0.19154000282287598,27\n8R08_1,1,3HHN_C,0.4781017005443573,0.2096100002527237,137\n8R08_1,2,3R1H_C,0.4723131060600281,0.19946999847888947,130\n8R08_1,3,8R57_A,0.0,0.23549999296665192,429\n8R08_1,4,5T5H_E,0.4789744019508362,0.2337699979543686,146\n8R08_1,5,6AZ3_3,0.469341903924942,0.20449000597000122,211\n7VPX_L,1,3HHN_C,0.47179678082466125,0.2002599984407425,137\n7VPX_L,2,3R1H_C,0.4828207492828369,0.21196000277996063,130\n7VPX_L,3,6WLN_A,0.0,0.27500998973846436,349\n7VPX_L,4,7ZJ4_E,0.0,0.24598999321460724,374\n7VPX_L,5,5T5H_E,0.48371028900146484,0.21122999489307404,146\n2NBX_A,1,3DHS_A,0.0,0.26754000782966614,268\n2NBX_A,2,4C4Q_N,0.0,0.3298099935054779,233\n2NBX_A,3,5A2Q_3,0.0,0.3300899863243103,257\n2NBX_A,4,3IZD_A,0.4542956054210663,0.37422001361846924,151\n2NBX_A,5,3JCS_4,0.0,0.2923400104045868,183\n4WFM_B,1,3NDB_M,0.5373808145523071,0.2796800136566162,136\n4WFM_B,2,3IZD_A,0.46222949028015137,0.2655999958515167,151\n4WFM_B,3,4E8V_A,0.0,0.2993299961090088,393\n4WFM_B,4,3IQR_A,0.48752331733703613,0.20091000199317932,94\n4WFM_B,5,3BWP_A,0.0,0.2464199960231781,412\n7R7C_1,1,5T2A_G,0.45485129952430725,0.17127999663352966,183\n7R7C_1,2,4V8M_BG,0.45873790979385376,0.18217000365257263,182\n7R7C_1,3,6T3N_A,0.0,0.18283000588417053,398\n7R7C_1,4,3BWP_A,0.0,0.2077299952507019,412\n7R7C_1,5,6T3S_A,0.0,0.1823599934577942,398\n7OQE_2,1,6JDV_B,0.45930975675582886,0.15751999616622925,147\n7OQE_2,2,5WLC_L0,0.0,0.19223999977111816,488\n7OQE_2,3,6ZQC_D2,0.0,0.1667499989271164,446\n7OQE_2,4,4FAU_A,0.0,0.15818999707698822,398\n7OQE_2,5,5J02_A,0.0,0.20118999481201172,418\n4CXG_1,1,3J0O_h,0.5731625556945801,0.6255499720573425,111\n4CXG_1,2,3IZD_A,0.4392256736755371,0.4135800004005432,151\n4CXG_1,3,3J16_J,0.0,0.1884700059890747,233\n4CXG_1,4,1GID_A,0.40829044580459595,0.2835800051689148,158\n4CXG_1,5,3V7E_C,0.44731733202934265,0.266620010137558,126\n5ZWO_H,1,5J02_A,0.0,0.17892000079154968,418\n5ZWO_H,2,4FAU_A,0.0,0.21154999732971191,398\n5ZWO_H,3,4FB0_A,0.0,0.1636199951171875,393\n5ZWO_H,4,4DS6_A,0.0,0.15175999701023102,422\n5ZWO_H,5,4FAX_A,0.0,0.14503000676631927,394\n5ZWM_H,1,3BWP_A,0.0,0.17396000027656555,412\n5ZWM_H,2,4E8V_A,0.0,0.15971000492572784,393\n5ZWM_H,3,4DS6_A,0.0,0.17323000729084015,422\n5ZWM_H,4,5J02_A,0.0,0.17781999707221985,418\n5ZWM_H,5,4FB0_A,0.0,0.177279993891716,393\n1HWQ_A,1,3TRA_A,0.3366478383541107,0.149509996175766,75\n1HWQ_A,2,1FFK_9,0.0,0.14826999604701996,122\n1HWQ_A,3,1F7Y_B,0.46918192505836487,0.19068999588489532,57\n1HWQ_A,4,1HQ1_B,0.4716040790081024,0.15357999503612518,49\n1HWQ_A,5,1EFW_C,0.48362499475479126,0.15338000655174255,73\n9FI8_hG,1,8HD7_N,0.0,0.14669999480247498,419\n9FI8_hG,2,7XD3_N,0.0,0.14776000380516052,426\n9FI8_hG,3,7XD7_N,0.0,0.17577999830245972,405\n9FI8_hG,4,6WLO_A,0.0,0.1851000040769577,338\n9FI8_hG,5,7XD6_N,0.0,0.15758000314235687,434\n5LYU_B,1,3IZD_A,0.0,0.3268499970436096,151\n5LYU_B,2,3NDB_M,0.0,0.35113000869750977,136\n5LYU_B,3,4UE5_A,0.0,0.3604699969291687,299\n5LYU_B,4,1L9A_B,0.0,0.3482399880886078,128\n5LYU_B,5,2L94_A,0.44893673062324524,0.3462800085544586,45\n7T1N_A,1,3IZD_A,0.0,0.36219000816345215,151\n7T1N_A,2,3NDB_M,0.0,0.28286001086235046,136\n7T1N_A,3,4UE5_A,0.0,0.30138999223709106,299\n7T1N_A,4,7JRT_A,0.0,0.22821000218391418,134\n7T1N_A,5,6YBS_A,0.0,0.30212000012397766,497\n8Q7Z_V,1,8BHF_21,0.6607544422149658,0.6499000191688538,76\n8Q7Z_V,2,7ZUW_6,0.5834214687347412,0.6424599885940552,76\n8Q7Z_V,3,6R6G_2,0.7165732383728027,0.649179995059967,75\n8Q7Z_V,4,7F36_H,0.7820483446121216,0.6518300175666809,76\n8Q7Z_V,5,6I7O_n,0.5824816226959229,0.6005799770355225,76\n8G8Z_R,1,7REX_B,0.5321084856987,0.31321001052856445,34\n8G8Z_R,2,6WLN_A,0.0,0.18542000651359558,349\n8G8Z_R,3,8HB3_B,0.5976938605308533,0.2305700033903122,31\n8G8Z_R,4,7BGE_a,0.0,0.17145000398159027,465\n8G8Z_R,5,7XD7_N,0.0,0.17872999608516693,405\n6B3K_R,1,5OB3_A,0.7915492653846741,0.4558599889278412,69\n6B3K_R,2,1L9A_B,0.5092166066169739,0.38433998823165894,128\n6B3K_R,3,3DIR_A,0.0,0.29155999422073364,174\n6B3K_R,4,3V7E_C,0.4778193533420563,0.36607998609542847,126\n6B3K_R,5,4LW0_A,0.43966591358184814,0.337660014629364,89\n8G4W_R,1,7REX_B,0.5094757080078125,0.3136900067329407,34\n8G4W_R,2,7BGE_a,0.0,0.17211000621318817,465\n8G4W_R,3,6WLN_A,0.0,0.21328000724315643,349\n8G4W_R,4,8HB1_B,0.6135911345481873,0.24476000666618347,30\n8G4W_R,5,6WLO_A,0.0,0.20920999348163605,338\n4UE4_A,1,4FAX_A,0.478157103061676,0.18881000578403473,394\n4UE4_A,2,4FB0_A,0.47723227739334106,0.18856999278068542,393\n4UE4_A,3,4E8V_A,0.47726723551750183,0.1397700011730194,393\n4UE4_A,4,4DS6_A,0.46515223383903503,0.1954299956560135,422\n4UE4_A,5,3BWP_A,0.47033217549324036,0.16857999563217163,412\n2N3R_A,1,2L3J_B,0.4128362238407135,0.2131199985742569,71\n2N3R_A,2,3IZD_A,0.0,0.21522000432014465,151\n2N3R_A,3,2XXA_F,0.0,0.18901999294757843,106\n2N3R_A,4,3V7E_C,0.0,0.17062999308109283,126\n2N3R_A,5,1WZ2_D,0.5450745224952698,0.18693000078201294,88\n2NBZ_A,1,2L3J_B,0.42337584495544434,0.4233799874782562,71\n2NBZ_A,2,2NUE_C,0.4455578327178955,0.3508700132369995,46\n2NBZ_A,3,2L94_A,0.3348689079284668,0.3791700005531311,45\n2NBZ_A,4,2N1Q_A,0.0,0.3086499869823456,155\n2NBZ_A,5,2XXA_F,0.0,0.36421999335289,106\n6ZDQ_C,1,3DIR_A,0.0,0.26965999603271484,174\n6ZDQ_C,2,3BWP_A,0.0,0.2192700058221817,412\n6ZDQ_C,3,6T3S_A,0.0,0.2283399999141693,398\n6ZDQ_C,4,4FB0_A,0.0,0.26620998978614807,393\n6ZDQ_C,5,4DS6_A,0.0,0.2333499938249588,422\n"}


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
