"""Method 1 (Rfam + Infernal) logic, copied from method1_rfam_infernal.ipynb so it can be tested.

The functions keep the notebook's behaviour. The only change is that they take their
inputs as arguments instead of reading notebook globals.
"""
import json
import os

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- data (notebook Step 3)


def read_c1_atoms(pdb_path):
    """Return {(residue number, insertion code): [x, y, z]} for the C1' atoms of the first model."""
    atoms = {}
    with open(pdb_path) as handle:
        for line in handle:
            if line.startswith('ENDMDL'):
                break
            if line[:6] in ('ATOM  ', 'HETATM') and line[12:16].strip() in ("C1'", 'C1*'):
                key = (int(line[22:26]), line[26].strip())
                atoms.setdefault(key, [float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return atoms


def load_data(data_dir):
    """Load the team dataset. Returns (db, SEQ, COORDS, LIB, QUERIES)."""
    db = pd.read_csv(f'{data_dir}/template_db.tsv', sep='\t', keep_default_na=False)
    extra = pd.DataFrame([json.loads(line) for line in open(f'{data_dir}/dataset.jsonl')])
    db = db.merge(extra[['chain_id', 'sequence', 'borderline']], on='chain_id', validate='one_to_one')
    db = db.sort_values('chain_id').reset_index(drop=True)
    residues = pd.read_csv(f'{data_dir}/residue_map.tsv', sep='\t', keep_default_na=False)

    coords = {}
    for chain_id, table in residues.sort_values('seq_pos').groupby('chain_id'):
        atoms = read_c1_atoms(f'{data_dir}/chains/{chain_id}.pdb')
        xyz = np.full((len(table), 3), np.nan)
        for i, (seq_id, icode) in enumerate(zip(table.auth_seq_id, table.icode)):
            if seq_id == '':
                continue
            key = (int(float(seq_id)), str(icode).strip())
            if key in atoms:
                xyz[i] = atoms[key]
        coords[chain_id] = xyz

    seq = dict(zip(db.chain_id, db.sequence))
    lib = np.where(db.split.values == 'train')[0]
    queries = np.where((db.split.values == 'test') & (~db.borderline.values.astype(bool)))[0]
    return db, seq, coords, lib, queries


# ---------------------------------------------------------------- leakage filter (Step 4)


def leakage_filter(db, query_index, candidates, use_date_cutoff=False):
    """True = template allowed. Removes the query itself, the same PDB entry and the same team family."""
    allowed = np.ones(len(candidates), dtype=bool)
    if query_index is None:
        return allowed
    query = db.iloc[query_index]
    table = db.iloc[candidates]
    allowed &= table.chain_id.values != query.chain_id
    allowed &= table.pdb_id.values != query.pdb_id
    allowed &= table.family.values != query.family
    if use_date_cutoff:
        allowed &= table.release_date.values < query.release_date
    return allowed


# ---------------------------------------------------------------- alignment (Step 4)

LETTER = {'A': 0, 'C': 1, 'G': 2, 'U': 3}
MATCH, MISMATCH, GAP = 2.0, -1.0, -2.0
SCORES = np.full((4, 4), MISMATCH)
np.fill_diagonal(SCORES, MATCH)


def encode(sequence):
    return np.array([LETTER[c] for c in sequence], dtype=np.int8)


def alignment_score(q, t):
    """Fast score-only alignment with free gaps at both ends (q, t are encoded)."""
    n = len(t)
    columns = np.arange(n + 1) * GAP
    previous = np.zeros(n + 1)
    best = 0.0
    for letter in q:
        step = np.maximum(previous[:-1] + SCORES[letter, t], previous[1:] + GAP)
        current = np.maximum.accumulate(np.r_[0.0, step] - columns) + columns
        best = max(best, current[-1])
        previous = current
    return max(best, previous.max())


def align(query, template):
    """Align two sequences. Returns matched position arrays (query_positions, template_positions)."""
    q, t = encode(query), encode(template)
    m, n = len(q), len(t)
    columns = np.arange(n + 1) * GAP
    H = np.zeros((m + 1, n + 1))
    for i in range(1, m + 1):
        step = np.maximum(H[i - 1, :-1] + SCORES[q[i - 1], t], H[i - 1, 1:] + GAP)
        H[i] = np.maximum.accumulate(np.r_[0.0, step] - columns) + columns
    end_j = int(H[m].argmax())
    end_i = int(H[:, n].argmax())
    i, j = (m, end_j) if H[m, end_j] >= H[end_i, n] else (end_i, n)
    query_positions, template_positions = [], []
    while i > 0 and j > 0:
        if np.isclose(H[i, j], H[i - 1, j - 1] + SCORES[q[i - 1], t[j - 1]]):
            i -= 1
            j -= 1
            query_positions.append(i)
            template_positions.append(j)
        elif np.isclose(H[i, j], H[i - 1, j] + GAP):
            i -= 1
        else:
            j -= 1
    return np.array(query_positions[::-1], dtype=int), np.array(template_positions[::-1], dtype=int)


def transfer_coordinates(query, template_seq, template_xyz):
    """Copy template C1' coordinates onto the query. Positions with no match stay NaN."""
    q_pos, t_pos = align(query, template_seq)
    xyz = np.full((len(query), 3), np.nan)
    identity = 0.0
    if len(q_pos):
        xyz[q_pos] = template_xyz[t_pos]
        identity = float(np.mean(encode(query)[q_pos] == encode(template_seq)[t_pos]))
    coverage = float(np.isfinite(xyz[:, 0]).mean())
    return xyz, identity, coverage


def write_c1_pdb(path, xyz):
    """Write C1' atoms as a PDB file (residue number = position + 1). NaN positions are skipped."""
    with open(path, 'w') as handle:
        atom = 0
        for i, point in enumerate(xyz):
            if np.isfinite(point[0]):
                atom += 1
                handle.write(f"ATOM  {atom:5d}  C1'   A A{i + 1:4d}    "
                             f"{point[0]:8.3f}{point[1]:8.3f}{point[2]:8.3f}  1.00  0.00           C\n")
        handle.write('END\n')


# ---------------------------------------------------------------- cmscan table (Step 7)


def read_tblout(path):
    """Read a cmscan --fmt 2 table. The first 20 columns are fixed in every Infernal 1.1 version."""
    rows = []
    for line in open(path):
        if line.startswith('#') or not line.strip():
            continue
        f = line.split()
        rows.append({'chain_id': f[3], 'rfam_name': f[1], 'rfam_id': f[2], 'clan': f[5],
                     'seq_from': int(f[9]), 'seq_to': int(f[10]), 'strand': f[11],
                     'score': float(f[16]), 'evalue': float(f[17]), 'olp': f[19]})
    return rows


def filter_hits(raw_hits):
    """Rfam's guide: drop hits that overlap a better hit ('='); keep the '+' strand only."""
    return raw_hits[(raw_hits.olp != '=') & (raw_hits.strand == '+')].sort_values(['chain_id', 'evalue'])


def families_by_chain(hits):
    return hits.groupby('chain_id').rfam_id.apply(set).to_dict()


# ---------------------------------------------------------------- retrieval (Step 8)


def rank_by_sequence(score_row, lib, mask, k):
    scores = np.where(mask, score_row, -np.inf)
    order = np.argsort(-scores, kind='stable')[:k]
    return [int(lib[i]) for i in order if np.isfinite(scores[i])]


def retrieve_rfam(db, lib, score_row, query_index, rfam_of, k=5, fallback=False):
    """Library templates that share an Rfam family with the query, ranked by sequence score."""
    families = rfam_of.get(db.chain_id[query_index], set())
    allowed = leakage_filter(db, query_index, lib)
    same_family = np.array([bool(rfam_of.get(c, set()) & families) for c in db.chain_id.values[lib]])
    chosen = rank_by_sequence(score_row, lib, allowed & same_family, k) if families else []
    if fallback and len(chosen) < k:
        unused = allowed & ~np.isin(lib, chosen)
        chosen += rank_by_sequence(score_row, lib, unused, k - len(chosen))
    return chosen


# ---------------------------------------------------------------- RNAPro file (Step 11)

RISE = 5.9


def fill_gaps(xyz):
    """RNAPro reads every position as a real atom, so blanks are filled (in the RNAPro file only)."""
    known = np.where(np.isfinite(xyz[:, 0]))[0]
    if len(known) == 0:
        return np.zeros_like(xyz)
    if len(known) == 1:
        filled = np.repeat(xyz[known], len(xyz), axis=0)
        filled[:, 0] += RISE * (np.arange(len(xyz)) - known[0])
        return filled
    filled = xyz.copy()
    positions = np.arange(len(xyz))
    for axis in range(3):
        filled[:, axis] = np.interp(positions, known, xyz[known, axis])
    for edge, inner, gap in ((known[0], known[1], range(known[0])),
                             (known[-1], known[-2], range(known[-1] + 1, len(xyz)))):
        step = xyz[edge] - xyz[inner]
        step = step / (np.linalg.norm(step) or 1.0) * RISE
        for position in gap:
            filled[position] = xyz[edge] + step * abs(position - edge)
    return filled


DATA_DIR = os.environ.get('METHOD1_DATA', os.path.join(os.path.dirname(__file__), '..', 'data', 'data_splits'))
