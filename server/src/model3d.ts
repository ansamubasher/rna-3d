/**
 * Demo 3D predictor and demo validation scorer.
 *
 * Stand-in for RNAPro + the gRNAde validation engine in demo mode:
 *  - buildModel(): a coarse-grained 3D model built from the secondary structure.
 *    Stems are rigid ideal A-form helices (right-handed, C1' radius 8.7 Å,
 *    rise 2.81 Å, twist 32.7°); loops and the arrangement of stems come from a
 *    stochastic distance-geometry fit, so every seed gives a different model.
 *    Each nucleotide gets P, C4', C1', a glycosidic N and one Watson-Crick-edge atom.
 *  - scoreModel(): a per-nucleotide "p(true nucleotide)" proxy and its perplexity,
 *    shaped like the output of validation_engine/validate.py.
 */
import { pairTable } from "./structure.js";

type V3 = [number, number, number];
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len = (a: V3) => Math.sqrt(dot(a, a));
const norm = (a: V3): V3 => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const dist = (a: V3, b: V3) => len(sub(a, b));

export function rng(seed: number) {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

const R_C1 = 8.7, RISE = 2.81, TWIST = (32.7 * Math.PI) / 180, PAIR_OFFSET = -2 * Math.asin(10.4 / (2 * 8.7));
const BOND = 5.9, PAIR_D = 10.4;

interface Stem { a: number[]; b: number[]; ideal: V3[] } // a[m] pairs with b[m]; ideal = [...a coords, ...b coords]

function findStems(pt: number[]): Stem[] {
  const stems: Stem[] = [];
  const used = new Set<number>();
  for (let i = 0; i < pt.length; i++) {
    const j = pt[i];
    if (j <= i || used.has(i)) continue;
    const a: number[] = [], b: number[] = [];
    let x = i, y = j;
    while (x < y && pt[x] === y && !used.has(x)) { a.push(x); b.push(y); used.add(x); used.add(y); x++; y--; }
    const ideal: V3[] = [];
    for (let m = 0; m < a.length; m++) ideal.push([R_C1 * Math.cos(m * TWIST), R_C1 * Math.sin(m * TWIST), m * RISE]);
    for (let m = 0; m < b.length; m++) {
      const th = m * TWIST + PAIR_OFFSET;
      ideal.push([R_C1 * Math.cos(th), R_C1 * Math.sin(th), m * RISE]);
    }
    stems.push({ a, b, ideal });
  }
  return stems;
}

/** Best proper rotation + translation taking `from` onto `to` (Horn's quaternion method). */
function superpose(from: V3[], to: V3[]): (p: V3) => V3 {
  const n = from.length;
  const cf: V3 = [0, 0, 0], ct: V3 = [0, 0, 0];
  for (let i = 0; i < n; i++) { cf[0] += from[i][0] / n; cf[1] += from[i][1] / n; cf[2] += from[i][2] / n; ct[0] += to[i][0] / n; ct[1] += to[i][1] / n; ct[2] += to[i][2] / n; }
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < n; i++) {
    const a = sub(from[i], cf), b = sub(to[i], ct);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) S[r][c] += a[r] * b[c];
  }
  const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = S;
  const K = [
    [xx + yy + zz, yz - zy, zx - xz, xy - yx],
    [yz - zy, xx - yy - zz, xy + yx, zx + xz],
    [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
    [xy - yx, zx + xz, yz + zy, -xx - yy + zz],
  ];
  // largest eigenvector by shifted power iteration
  let q = [1, 0, 0, 0];
  const shift = Math.abs(xx) + Math.abs(yy) + Math.abs(zz) + Math.abs(xy) + Math.abs(xz) + Math.abs(yx) + Math.abs(yz) + Math.abs(zx) + Math.abs(zy) + 1;
  for (let it = 0; it < 200; it++) {
    const nq = [0, 0, 0, 0];
    for (let r = 0; r < 4; r++) { nq[r] = shift * q[r]; for (let c = 0; c < 4; c++) nq[r] += K[r][c] * q[c]; }
    const l = Math.hypot(...nq) || 1;
    q = nq.map((v) => v / l);
  }
  const [w, x, y, z] = q;
  const R = [
    [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
  ];
  return (p: V3) => {
    const d = sub(p, cf);
    return add([R[0][0] * d[0] + R[0][1] * d[1] + R[0][2] * d[2], R[1][0] * d[0] + R[1][1] * d[1] + R[1][2] * d[2], R[2][0] * d[0] + R[2][1] * d[1] + R[2][2] * d[2]], ct);
  };
}

export interface Model { coords: V3[]; pt: number[] }

export function buildModel(seq: string, dotBracket: string, seed: number): Model {
  const N = seq.length;
  const rand = rng(seed);
  const pt = pairTable(dotBracket);
  const stems = findStems(pt);
  const stemOf = new Array(N).fill(-1);
  stems.forEach((s, k) => [...s.a, ...s.b].forEach((i) => (stemOf[i] = k)));

  // constraints [i, j, target, weight]
  const cons: [number, number, number, number][] = [];
  for (const s of stems) {
    const idx = [...s.a, ...s.b];
    for (let p = 0; p < idx.length; p++) for (let r = p + 1; r < idx.length; r++) cons.push([idx[p], idx[r], dist(s.ideal[p], s.ideal[r]), 1]);
  }
  for (let i = 0; i + 1 < N; i++) if (!(stemOf[i] >= 0 && stemOf[i] === stemOf[i + 1])) cons.push([i, i + 1, BOND, 1]);
  for (let i = 0; i + 2 < N; i++) if (stemOf[i] < 0 || stemOf[i] !== stemOf[i + 2]) cons.push([i, i + 2, 9 + rand() * 3, 0.15]);
  const constrained = new Set(cons.map(([i, j]) => i * N + j));

  // start: random walk
  const x: V3[] = [];
  let cur: V3 = [0, 0, 0];
  for (let i = 0; i < N; i++) {
    const d = norm([rand() - 0.5, rand() - 0.5, rand() - 0.5]);
    cur = add(cur, mul(d, BOND));
    x.push(cur);
  }
  const rgTarget = 4.2 * Math.pow(N, 0.38);

  const snapStems = () => {
    for (const s of stems) {
      const idx = [...s.a, ...s.b];
      if (idx.length < 3) continue;
      const f = superpose(s.ideal, idx.map((i) => x[i]));
      idx.forEach((i, p) => (x[i] = f(s.ideal[p])));
    }
  };

  const relax = (epochs: number, frozen: boolean[] | null) => {
    for (let e = 0; e < epochs; e++) {
      const eta = Math.max(0.02, Math.exp(-e / (epochs / 4)));
      for (let k = cons.length - 1; k > 0; k--) { const r = Math.floor(rand() * (k + 1)); [cons[k], cons[r]] = [cons[r], cons[k]]; }
      for (const [i, j, d, w] of cons) {
        const v = sub(x[j], x[i]);
        const r = len(v) || 1e-3;
        const m = ((r - d) / 2) * Math.min(1, w * eta * 2);
        const u = mul(v, m / r);
        if (!frozen?.[i]) x[i] = add(x[i], u);
        if (!frozen?.[j]) x[j] = sub(x[j], u);
      }
      // soft repulsion
      for (let i = 0; i < N; i++) for (let j = i + 3; j < N; j++) {
        if (constrained.has(i * N + j)) continue;
        const v = sub(x[j], x[i]);
        const r = len(v);
        if (r < 7 && r > 1e-6) {
          const u = mul(v, ((r - 7) / 2) * 0.5 / r);
          if (!frozen?.[i]) x[i] = add(x[i], u);
          if (!frozen?.[j]) x[j] = sub(x[j], u);
        }
      }
      // gentle compaction
      const c: V3 = mul(x.reduce((a, b) => add(a, b), [0, 0, 0] as V3), 1 / N);
      for (let i = 0; i < N; i++) {
        if (frozen?.[i]) continue;
        const v = sub(x[i], c), r = len(v);
        if (r > rgTarget * 1.4) x[i] = sub(x[i], mul(v, (0.04 * eta * (r - rgTarget * 1.4)) / r));
      }
      if (e % 15 === 14) snapStems();
    }
  };

  const epochs = N > 300 ? 120 : 220;
  relax(epochs, null);
  snapStems();
  const frozen = stemOf.map((s) => s >= 0);
  relax(40, frozen);
  // centre at origin
  const c: V3 = mul(x.reduce((a, b) => add(a, b), [0, 0, 0] as V3), 1 / N);
  return { coords: x.map((p) => sub(p, c)), pt };
}

const PURINE = new Set(["A", "G"]);

/** Coarse atoms per residue, written as PDB with CONECT records. bfactors are 0-100. */
export function toPdb(seq: string, model: Model, bfactors: number[], title: string): string {
  const { coords: x, pt } = model;
  const N = seq.length;
  const centre: V3 = [0, 0, 0];
  const lines: string[] = [`HEADER    RNA DEMO MODEL`, `TITLE     ${title}`, `REMARK   1 DEMO MODE: COARSE-GRAINED MODEL BUILT FROM THE SECONDARY STRUCTURE.`, `REMARK   1 NOT AN RNAPRO PREDICTION. B-FACTOR = 100 * P(TRUE NUCLEOTIDE) (DEMO SCORE).`];
  let serial = 1;
  const atomSerial: Record<string, number>[] = [];
  const fmt = (n: number, w: number, d = 3) => n.toFixed(d).padStart(w);
  for (let i = 0; i < N; i++) {
    const t = norm(sub(x[Math.min(N - 1, i + 1)], x[Math.max(0, i - 1)]));
    let b: V3 = pt[i] >= 0 ? norm(sub(x[pt[i]], x[i])) : norm(sub(centre, x[i]));
    b = norm(sub(b, mul(t, dot(b, t))));
    const pur = PURINE.has(seq[i]);
    const atoms: [string, string, V3][] = [
      ["P", "P", add(x[i], add(mul(b, -3.0), mul(t, -2.6)))],
      ["C4'", "C", add(x[i], add(mul(b, -1.4), mul(t, -1.9)))],
      ["C1'", "C", x[i]],
      [pur ? "N9" : "N1", "N", add(x[i], mul(b, 1.47))],
      [pur ? "N1" : "N3", "N", add(x[i], mul(b, pur ? 4.6 : 2.8))],
    ];
    atomSerial[i] = {};
    for (const [name, el, p] of atoms) {
      const nm = name.length < 4 ? ` ${name}`.padEnd(4) : name;
      lines.push(
        `ATOM  ${String(serial).padStart(5)} ${nm} ${"  " + seq[i]} A${String(i + 1).padStart(4)}    ${fmt(p[0], 8)}${fmt(p[1], 8)}${fmt(p[2], 8)}${fmt(1, 6, 2)}${fmt(bfactors[i] ?? 0, 6, 2)}          ${el.padStart(2)}`,
      );
      atomSerial[i][name] = serial++;
    }
  }
  lines.push(`TER   ${String(serial).padStart(5)}      ${seq[N - 1].padStart(3)} A${String(N).padStart(4)}`);
  const conect = (a: number, b: number) => lines.push(`CONECT${String(a).padStart(5)}${String(b).padStart(5)}`);
  for (let i = 0; i < N; i++) {
    const s = atomSerial[i];
    const pur = PURINE.has(seq[i]);
    conect(s["P"], s["C4'"]);
    conect(s["C4'"], s["C1'"]);
    conect(s["C1'"], s[pur ? "N9" : "N1"]);
    conect(s[pur ? "N9" : "N1"], s[pur ? "N1" : "N3"]);
    if (i + 1 < N) conect(s["C4'"], atomSerial[i + 1]["P"]);
  }
  lines.push("END");
  return lines.join("\n") + "\n";
}

const PAIR_P: Record<string, number> = { GC: 0.66, CG: 0.66, AU: 0.58, UA: 0.58, GU: 0.48, UG: 0.48 };

export interface Score { perNucleotide: number[]; perplexity: number }

/** Demo stand-in for gRNAde teacher-forced perplexity. */
export function scoreModel(seq: string, model: Model, seed: number): Score {
  const rand = rng(seed ^ 0x9e3779b9);
  const { coords: x, pt } = model;
  const N = seq.length;
  const quality = 0.9 + rand() * 0.14;
  const p: number[] = [];
  for (let i = 0; i < N; i++) {
    let v: number;
    if (pt[i] >= 0) {
      const dev = Math.abs(dist(x[i], x[pt[i]]) - PAIR_D);
      v = (PAIR_P[seq[i] + seq[pt[i]]] ?? 0.4) * Math.exp(-dev / 5);
    } else v = 0.38;
    let clashes = 0;
    for (let j = 0; j < N; j++) if (Math.abs(i - j) > 1 && dist(x[i], x[j]) < 4.5) clashes++;
    v *= Math.pow(0.85, clashes) * quality * (1 + (rand() - 0.5) * 0.12);
    p.push(Math.min(0.97, Math.max(0.05, v)));
  }
  const meanNll = -p.reduce((a, b) => a + Math.log(b), 0) / N;
  return { perNucleotide: p.map((v) => Math.round(v * 1000) / 1000), perplexity: Math.round(Math.exp(meanNll) * 10000) / 10000 };
}

/** Same rule as validation_engine/src/rank.py: z-score within the target, final = -z. */
export function rankByPerplexity(ppl: number[]): { order: number[]; z: number[]; final: number[]; method: string } {
  const n = ppl.length;
  const mean = ppl.reduce((a, b) => a + b, 0) / n;
  const std = Math.sqrt(ppl.reduce((a, b) => a + (b - mean) ** 2, 0) / n);
  const useZ = n >= 3 && std > 0;
  const z = ppl.map((v) => (useZ ? (v - mean) / std : 0));
  const final = ppl.map((v, i) => (useZ ? -z[i] : -v));
  const order = [...Array(n).keys()].sort((a, b) => final[b] - final[a]);
  return { order, z, final, method: useZ ? "zscore" : "raw_perplexity" };
}
