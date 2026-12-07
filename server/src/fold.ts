/**
 * Demo secondary-structure folder.
 *
 * A compact Zuker-style minimum-free-energy algorithm with simplified
 * nearest-neighbour (Turner-like) parameters. It stands in for ViennaRNA's
 * RNAfold in demo mode: the dot-brackets are plausible and the free energies
 * are in the right range, but they will not match RNAfold exactly.
 */

const RT = 0.6163; // kcal/mol at 37 °C
const MIN_HAIRPIN = 3;
const MAX_LOOP = 30;
const INF = 1e9;

const CAN_PAIR = new Set(["AU", "UA", "GC", "CG", "GU", "UG"]);
export const canPair = (a: string, b: string) => CAN_PAIR.has(a + b);

// Watson-Crick stacks, key = 5'XY3' / 3'X'Y'5' written as "XY/X'Y'".
const WC_STACKS: Record<string, number> = {
  "AA/UU": -0.93, "AU/UA": -1.1, "UA/AU": -1.33, "CU/GA": -2.08, "CA/GU": -2.11,
  "GU/CA": -2.24, "GA/CU": -2.35, "CG/GC": -2.36, "GG/CC": -3.26, "GC/CG": -3.42,
};
const STACK: Record<string, number> = {};
for (const [k, v] of Object.entries(WC_STACKS)) {
  const [top, bot] = k.split("/");
  STACK[k] = v;
  // the same stack read from the other strand
  STACK[`${bot[1]}${bot[0]}/${top[1]}${top[0]}`] = v;
}

/** Stacking energy of pair (i,j) on top of pair (i+1,j-1). */
function stackE(s: string, i: number, j: number): number {
  const key = `${s[i]}${s[i + 1]}/${s[j]}${s[j - 1]}`;
  if (key in STACK) return STACK[key];
  const gu = (a: string, b: string) => (a + b === "GU" || a + b === "UG");
  const n = (gu(s[i], s[j]) ? 1 : 0) + (gu(s[i + 1], s[j - 1]) ? 1 : 0);
  return n === 2 ? -0.5 : -1.3;
}

const terminalPenalty = (a: string, b: string) => (a === "G" || a === "C") && (b === "G" || b === "C") ? 0 : 0.45;

const HAIRPIN_INIT = [INF, INF, INF, 5.4, 5.6, 5.7, 5.4, 6.0, 6.1, 6.2];
function hairpinE(s: string, i: number, j: number): number {
  const n = j - i - 1;
  if (n < MIN_HAIRPIN) return INF;
  let e = n <= 9 ? HAIRPIN_INIT[n] : 6.2 + 1.75 * RT * Math.log(n / 9);
  e += terminalPenalty(s[i], s[j]);
  if (n > 3 && s[i + 1] === s[j - 1] && (s[i + 1] === "G" || s[i + 1] === "U")) e -= 0.8; // GG / UU first mismatch bonus
  return e;
}

function interiorE(s: string, i: number, j: number, k: number, l: number): number {
  const n1 = k - i - 1;
  const n2 = j - l - 1;
  if (n1 === 0 && n2 === 0) return stackE(s, i, j);
  if (n1 === 0 || n2 === 0) {
    const n = n1 + n2;
    // a single-nucleotide bulge keeps the stack of the two pairs around it
    if (n === 1) return 3.8 + (STACK[`${s[i]}${s[k]}/${s[j]}${s[l]}`] ?? -1.3);
    return 2.8 + 1.75 * RT * Math.log(n) + terminalPenalty(s[i], s[j]) + terminalPenalty(s[k], s[l]);
  }
  const n = n1 + n2;
  const asym = Math.min(3, 0.6 * Math.abs(n1 - n2));
  const init = n <= 4 ? 1.1 : 2.0 + 1.08 * Math.log(n / 6 + 1);
  return init + asym + terminalPenalty(s[i], s[j]) + terminalPenalty(s[k], s[l]);
}

const ML_A = 3.4, ML_B = 0.0, ML_C = 0.4;

export interface FoldResult { dotBracket: string; mfe: number }

export function fold(seq: string): FoldResult {
  const s = seq.toUpperCase().replace(/T/g, "U");
  const N = s.length;
  const V = Array.from({ length: N }, () => new Float64Array(N).fill(INF));
  const WM = Array.from({ length: N }, () => new Float64Array(N).fill(INF));

  for (let d = MIN_HAIRPIN + 1; d < N; d++) {
    for (let i = 0; i + d < N; i++) {
      const j = i + d;
      if (canPair(s[i], s[j])) {
        let best = hairpinE(s, i, j);
        for (let k = i + 1; k <= Math.min(i + MAX_LOOP + 1, j - MIN_HAIRPIN - 2); k++) {
          const n1 = k - i - 1;
          for (let l = j - 1; l > k + MIN_HAIRPIN; l--) {
            const n2 = j - l - 1;
            if (n1 + n2 > MAX_LOOP) break;
            if (V[k][l] >= INF || !canPair(s[k], s[l])) continue;
            const e = V[k][l] + interiorE(s, i, j, k, l);
            if (e < best) best = e;
          }
        }
        // multiloop closed by (i,j)
        for (let u = i + 2; u < j - 1; u++) {
          const e = WM[i + 1][u] + WM[u + 1][j - 1] + ML_A + ML_C + terminalPenalty(s[i], s[j]);
          if (e < best) best = e;
        }
        V[i][j] = best;
      }
      // WM: part of a multiloop with at least one branch
      let wm = INF;
      if (V[i][j] < INF) wm = V[i][j] + ML_C + terminalPenalty(s[i], s[j]);
      if (WM[i + 1][j] + ML_B < wm) wm = WM[i + 1][j] + ML_B;
      if (WM[i][j - 1] + ML_B < wm) wm = WM[i][j - 1] + ML_B;
      for (let u = i + 1; u < j; u++) {
        const e = WM[i][u] + WM[u + 1][j];
        if (e < wm) wm = e;
      }
      WM[i][j] = wm;
    }
  }

  // exterior loop
  const W = new Float64Array(N + 1);
  for (let j = 1; j <= N; j++) {
    let best = W[j - 1];
    for (let i = 0; i < j - MIN_HAIRPIN - 1; i++) {
      const v = V[i][j - 1];
      if (v >= INF) continue;
      const e = W[i] + v + terminalPenalty(s[i], s[j - 1]);
      if (e < best) best = e;
    }
    W[j] = best;
  }

  // traceback
  const pairs: [number, number][] = [];
  const stack: [string, number, number][] = [["W", 0, N]];
  const near = (a: number, b: number) => Math.abs(a - b) < 1e-6;
  while (stack.length) {
    const [kind, i, j] = stack.pop()!;
    if (kind === "W") {
      if (j <= 0) continue;
      if (near(W[j], W[j - 1])) { stack.push(["W", 0, j - 1]); continue; }
      for (let k = 0; k < j - MIN_HAIRPIN - 1; k++) {
        const v = V[k][j - 1];
        if (v < INF && near(W[j], W[k] + v + terminalPenalty(s[k], s[j - 1]))) {
          stack.push(["W", 0, k], ["V", k, j - 1]);
          break;
        }
      }
    } else if (kind === "V") {
      pairs.push([i, j]);
      const target = V[i][j];
      if (near(target, hairpinE(s, i, j))) continue;
      let found = false;
      for (let k = i + 1; k <= Math.min(i + MAX_LOOP + 1, j - MIN_HAIRPIN - 2) && !found; k++) {
        for (let l = j - 1; l > k + MIN_HAIRPIN; l--) {
          if ((k - i - 1) + (j - l - 1) > MAX_LOOP) break;
          if (V[k][l] >= INF || !canPair(s[k], s[l])) continue;
          if (near(target, V[k][l] + interiorE(s, i, j, k, l))) { stack.push(["V", k, l]); found = true; break; }
        }
      }
      if (found) continue;
      for (let u = i + 2; u < j - 1; u++) {
        if (near(target, WM[i + 1][u] + WM[u + 1][j - 1] + ML_A + ML_C + terminalPenalty(s[i], s[j]))) {
          stack.push(["M", i + 1, u], ["M", u + 1, j - 1]);
          break;
        }
      }
    } else {
      // M
      const t = WM[i][j];
      if (V[i][j] < INF && near(t, V[i][j] + ML_C + terminalPenalty(s[i], s[j]))) { stack.push(["V", i, j]); continue; }
      if (i + 1 <= j && near(t, WM[i + 1][j] + ML_B)) { stack.push(["M", i + 1, j]); continue; }
      if (j - 1 >= i && near(t, WM[i][j - 1] + ML_B)) { stack.push(["M", i, j - 1]); continue; }
      for (let u = i + 1; u < j; u++) {
        if (near(t, WM[i][u] + WM[u + 1][j])) { stack.push(["M", i, u], ["M", u + 1, j]); break; }
      }
    }
  }

  const db = Array(N).fill(".");
  for (const [i, j] of pairs) { db[i] = "("; db[j] = ")"; }
  return { dotBracket: db.join(""), mfe: Math.round(Math.min(0, W[N]) * 100) / 100 };
}
