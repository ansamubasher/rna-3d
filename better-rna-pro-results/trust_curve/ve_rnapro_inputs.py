"""
ve_rnapro_inputs.py - Kaggle script (CPU): RNAPro inputs for the validation-engine pipeline.

Same recipe as the group's rnapro_inputs_test.py (template-finder/rnapro/), rebuilt so that it runs from
sources this account can read:
    alizehadeel/dataprep          chains/<chain_id>.pdb, dataset.jsonl, residue_map.tsv (shared notebook)
    stanford-rna-3d-folding       MSA/ and MSA_v2/ (competition data)
    ansamubasher/ve-code          meta/chain_list.tsv, meta/splits.tsv (release dates, train/test split)

What it builds, for the 176 TEST chains of splits.tsv:
    search    john's composite score (0.4 global + 0.3 local alignment + 0.2 composition cosine + 0.1 3-mer
              Jaccard, john's length filter) against the 1,549 TRAIN chains, date filter (template released
              strictly before the query), john's final five (diversity step). Same as john_search.py.
    adapt     john's adapt_template_to_query (global alignment, template C1' copied, gaps filled).
              "Plain" templates: no refinement and no noise, as in the group's test runs (Steps 30-33).
    MSA       the competition MSA of the chain (own name first, else the file whose first row is the sequence),
              kept only if all rows have one length and row 1 equals the sequence. Same rule as the group.
    natives   C1' of every test chain at every sequence position (NaN = not resolved), for scoring later.

Outputs (/kaggle/working):
    john_templates_plain.csv   RNAPro template input (ID, resname, resid, x_1..z_5)
    msa/<id>.MSA.fasta         MSAs of the chains in subset_all.csv
    subset_all.csv             every test chain with a usable MSA (target_id, sequence, length)
    subset_smoke.csv           5 short chains from it, for the trial run
    natives_c1.npz             chain_ids, seq_<id>, c1_<id> for those chains
    chosen_templates.csv       the five templates per chain and john's score
    ve_inputs.json             counts and checks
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


if __name__ == "__main__":
    sys.exit(main())
