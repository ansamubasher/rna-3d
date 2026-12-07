/**
 * Demo template search over the project's real template library
 * (the 1,549 training chains from dataset.jsonl / template_db.tsv).
 *
 * Two of the project's ten search methods are run here for real:
 *   - 3-mer similarity (cosine of 3-mer count vectors)
 *   - sequence identity from a semi-global alignment (stand-in for MMseqs2)
 * A simple weighted score stands in for the LightGBM LambdaRank selector,
 * and identity-only ranking stands in for the baseline (first-place) search.
 */
import fs from "node:fs";
import path from "node:path";

export interface Chain { id: string; pdb: string; split: string; family: number; release: string | null; seq: string }

export interface TemplateHit {
  chainId: string; pdbId: string; family: number; release: string | null; length: number;
  kmer: number; identity: number; coverage: number; score: number; foundBy: string[];
}

const DATA = path.resolve(process.cwd(), "data", "chains.json");
let library: (Chain & { vec: Map<string, number>; norm: number })[] | null = null;

function kmerVec(s: string, k = 3) {
  const m = new Map<string, number>();
  for (let i = 0; i + k <= s.length; i++) { const w = s.slice(i, i + k); m.set(w, (m.get(w) ?? 0) + 1); }
  let n = 0; for (const v of m.values()) n += v * v;
  return { vec: m, norm: Math.sqrt(n) || 1 };
}

function loadLibrary() {
  if (library) return library;
  const chains: Chain[] = JSON.parse(fs.readFileSync(DATA, "utf8"));
  library = chains.filter((c) => c.split === "train").map((c) => ({ ...c, ...kmerVec(c.seq) }));
  return library;
}

export function librarySize() { return loadLibrary().length; }

/** Semi-global alignment identity (free end gaps), normalised by query length. */
function alignIdentity(q: string, t: string): { identity: number; coverage: number } {
  const n = q.length, m = t.length;
  const MATCH = 2, MIS = -1, GAP = -2;
  let prev = new Int32Array(m + 1), prevId = new Int32Array(m + 1), prevAl = new Int32Array(m + 1);
  let cur = new Int32Array(m + 1), curId = new Int32Array(m + 1), curAl = new Int32Array(m + 1);
  let best = -1e9, bestId = 0, bestAl = 0;
  for (let i = 1; i <= n; i++) {
    cur[0] = 0; curId[0] = 0; curAl[0] = 0; // free leading gap in target
    for (let j = 1; j <= m; j++) {
      const isM = q[i - 1] === t[j - 1];
      let s = prev[j - 1] + (isM ? MATCH : MIS), id = prevId[j - 1] + (isM ? 1 : 0), al = prevAl[j - 1] + 1;
      if (prev[j] + GAP > s) { s = prev[j] + GAP; id = prevId[j]; al = prevAl[j]; }
      if (cur[j - 1] + GAP > s) { s = cur[j - 1] + GAP; id = curId[j - 1]; al = curAl[j - 1]; }
      cur[j] = s; curId[j] = id; curAl[j] = al;
    }
    if (i === n) for (let j = 0; j <= m; j++) if (cur[j] > best) { best = cur[j]; bestId = curId[j]; bestAl = curAl[j]; }
    [prev, cur] = [cur, prev]; [prevId, curId] = [curId, prevId]; [prevAl, curAl] = [curAl, prevAl];
  }
  return { identity: bestId / n, coverage: Math.min(1, bestAl / n) };
}

export interface SearchResult { selected: TemplateHit[]; baseline: TemplateHit[]; poolSize: number; libraryChains: number }

export function searchTemplates(query: string, topK = 5): SearchResult {
  const lib = loadLibrary();
  const q = kmerVec(query);
  // method 1: 3-mer similarity over the whole library
  const kmerScored = lib.map((c) => {
    let dot = 0;
    for (const [w, v] of q.vec) { const t = c.vec.get(w); if (t) dot += v * t; }
    return { c, kmer: dot / (q.norm * c.norm) };
  });
  const byKmer = [...kmerScored].sort((a, b) => b.kmer - a.kmer).slice(0, 40);
  // method 2: identity search on length-compatible chains (pre-filtered by 3-mer for speed)
  const lenOk = kmerScored
    .filter(({ c }) => c.seq.length >= query.length * 0.5 && c.seq.length <= query.length * 2.5)
    .sort((a, b) => b.kmer - a.kmer)
    .slice(0, 120);
  const pool = new Map<string, TemplateHit>();
  for (const { c, kmer } of [...byKmer, ...lenOk]) {
    if (pool.has(c.id)) continue;
    const { identity, coverage } = alignIdentity(query, c.seq);
    pool.set(c.id, {
      chainId: c.id, pdbId: c.pdb, family: c.family, release: c.release, length: c.seq.length,
      kmer: round(kmer), identity: round(identity), coverage: round(coverage), score: 0, foundBy: [],
    });
  }
  const hits = [...pool.values()];
  const topBy = (key: "kmer" | "identity") => new Set([...hits].sort((a, b) => b[key] - a[key]).slice(0, 10).map((h) => h.chainId));
  const kTop = topBy("kmer"), iTop = topBy("identity");
  for (const h of hits) {
    if (kTop.has(h.chainId)) h.foundBy.push("3-mer similarity");
    if (iTop.has(h.chainId)) h.foundBy.push("Sequence identity");
    // demo selector: weighted evidence (agreement between methods counts as a feature, as in the real selector)
    h.score = round(0.45 * h.identity * h.coverage + 0.4 * h.kmer + 0.15 * (h.foundBy.length / 2));
  }
  const dedupe = (list: TemplateHit[]) => {
    // drop near-duplicates: same PDB entry or identical sequence length + identity
    const out: TemplateHit[] = []; const seenPdb = new Set<string>();
    for (const h of list) { if (seenPdb.has(h.pdbId)) continue; seenPdb.add(h.pdbId); out.push(h); if (out.length === topK) break; }
    return out;
  };
  const selected = dedupe([...hits].filter((h) => h.foundBy.length).sort((a, b) => b.score - a.score));
  const baseline = dedupe([...hits].sort((a, b) => b.identity - a.identity));
  return { selected, baseline, poolSize: hits.filter((h) => h.foundBy.length).length, libraryChains: lib.length };
}

const round = (x: number) => Math.round(x * 1000) / 1000;

/** A template hit for a chain picked by the real search code (bridge.py): library metadata + identity, 3-mer, coverage. */
export function hitFromChain(query: string, chainId: string, score: number, foundBy: string[]): TemplateHit {
  const lib = loadLibrary();
  const c = lib.find((x) => x.id === chainId);
  if (!c) {
    return { chainId, pdbId: chainId.split("_")[0], family: -1, release: null, length: 0, kmer: 0, identity: 0, coverage: 0, score: round(score), foundBy };
  }
  const q = kmerVec(query);
  let dot = 0;
  for (const [w, v] of q.vec) { const t = c.vec.get(w); if (t) dot += v * t; }
  const { identity, coverage } = alignIdentity(query, c.seq);
  return {
    chainId, pdbId: c.pdb, family: c.family, release: c.release, length: c.seq.length,
    kmer: round(dot / (q.norm * c.norm)), identity: round(identity), coverage: round(coverage), score: round(score), foundBy,
  };
}
