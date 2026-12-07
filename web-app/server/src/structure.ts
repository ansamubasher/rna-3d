/** Sequence / dot-bracket validation and secondary-structure element parsing. */

export const MAX_LENGTH = 500; // gRNAde checkpoint was trained on RNAs up to 500 nt
export const MIN_LENGTH = 10;

const OPEN = "([{<";
const CLOSE = ")]}>";

export interface ValidationError { field: "sequence" | "dotBracket"; message: string; position?: number }

/** Clean pasted or uploaded text: drop FASTA headers and whitespace, upper-case, T -> U. */
export function cleanSequence(raw: string): string {
  return raw
    .split(/\r?\n/)
    .filter((l) => !l.trim().startsWith(">"))
    .join("")
    .replace(/\s+/g, "")
    .toUpperCase()
    .replace(/T/g, "U");
}

export function validateInput(sequence: string, dotBracket?: string | null): ValidationError[] {
  const errors: ValidationError[] = [];
  if (!sequence) {
    errors.push({ field: "sequence", message: "Enter an RNA sequence or upload a file." });
    return errors;
  }
  for (let i = 0; i < sequence.length; i++) {
    if (!"ACGU".includes(sequence[i])) {
      errors.push({ field: "sequence", position: i + 1, message: `Position ${i + 1} contains an invalid character "${sequence[i]}". Only A, C, G and U are allowed.` });
      break;
    }
  }
  if (sequence.length > MAX_LENGTH) {
    errors.push({ field: "sequence", message: `The sequence is ${sequence.length} nucleotides long. The maximum is ${MAX_LENGTH}.` });
  } else if (sequence.length < MIN_LENGTH) {
    errors.push({ field: "sequence", message: `The sequence is ${sequence.length} nucleotides long. The minimum is ${MIN_LENGTH}.` });
  }
  if (dotBracket) {
    if (dotBracket.length !== sequence.length) {
      errors.push({ field: "dotBracket", message: `The dot-bracket has ${dotBracket.length} characters but the sequence has ${sequence.length} nucleotides. They must be the same length.` });
    }
    const stacks: number[][] = OPEN.split("").map(() => []);
    for (let i = 0; i < dotBracket.length; i++) {
      const c = dotBracket[i];
      const o = OPEN.indexOf(c), cl = CLOSE.indexOf(c);
      if (o >= 0) stacks[o].push(i);
      else if (cl >= 0) {
        if (!stacks[cl].length) {
          errors.push({ field: "dotBracket", position: i + 1, message: `Position ${i + 1} has a closing "${c}" with no matching opening bracket.` });
          return errors;
        }
        stacks[cl].pop();
      } else if (c !== ".") {
        errors.push({ field: "dotBracket", position: i + 1, message: `Position ${i + 1} contains an invalid character "${c}". Use . ( ) [ ] { } < > only.` });
        return errors;
      }
    }
    for (let t = 0; t < stacks.length; t++) {
      if (stacks[t].length) {
        const p = stacks[t][stacks[t].length - 1] + 1;
        errors.push({ field: "dotBracket", position: p, message: `Position ${p} has an opening "${OPEN[t]}" that is never closed.` });
        return errors;
      }
    }
  }
  return errors;
}

/** pairTable[i] = partner index (0-based) or -1. Handles ()[]{}<> brackets. */
export function pairTable(db: string): number[] {
  const pt = Array(db.length).fill(-1);
  const stacks: number[][] = OPEN.split("").map(() => []);
  for (let i = 0; i < db.length; i++) {
    const o = OPEN.indexOf(db[i]), c = CLOSE.indexOf(db[i]);
    if (o >= 0) stacks[o].push(i);
    else if (c >= 0) {
      const j = stacks[c].pop();
      if (j !== undefined) { pt[i] = j; pt[j] = i; }
    }
  }
  return pt;
}

/** Pairs written with () only, i.e. the nested part used for layout. */
export function nestedPairs(db: string): number[] {
  return pairTable(db.replace(/[[\]{}<>]/g, "."));
}

export interface Element { id: string; type: "stem" | "hairpin" | "internal" | "bulge" | "multiloop" | "exterior" | "pseudoknot"; positions: number[]; label: string }

/** Split a structure into stems, loops and pseudoknots (positions are 1-based). */
export function parseElements(db: string): Element[] {
  const N = db.length;
  const pt = nestedPairs(db);
  const full = pairTable(db);
  const elements: Element[] = [];
  const seen = new Set<string>();

  // stems: runs of stacked () pairs
  const inStem = new Array(N).fill(false);
  let stemNo = 0;
  for (let i = 0; i < N; i++) {
    const j = pt[i];
    if (j <= i || inStem[i]) continue;
    const pos: number[] = [];
    let a = i, b = j;
    while (a < b && pt[a] === b) {
      pos.push(a, b);
      inStem[a] = inStem[b] = true;
      a++; b--;
    }
    stemNo++;
    elements.push({ id: `S${stemNo}`, type: "stem", positions: pos.map((p) => p + 1).sort((x, y) => x - y), label: `Stem ${stemNo} (${pos.length / 2} bp)` });
  }

  // loops: walk each loop closed by a pair (i,j) whose inner side is not stacked
  let h = 0, il = 0, bu = 0, ml = 0;
  for (let i = 0; i < N; i++) {
    const j = pt[i];
    if (j <= i) continue;
    if (pt[i + 1] === j - 1) continue; // stacked, not a loop
    const unpaired: number[] = [];
    let branches = 0;
    let k = i + 1;
    while (k < j) {
      if (pt[k] > k) { branches++; k = pt[k] + 1; }
      else { if (full[k] < 0) unpaired.push(k); k++; }
    }
    const key = `${i}-${j}`;
    if (seen.has(key)) continue;
    seen.add(key);
    const pos = unpaired.map((p) => p + 1);
    if (branches === 0) {
      h++; elements.push({ id: `H${h}`, type: "hairpin", positions: pos, label: `Hairpin loop ${h} (${pos.length} nt)` });
    } else if (branches === 1) {
      // left and right unpaired counts
      let inner = i + 1; while (pt[inner] < 0) inner++;
      const left = inner - i - 1, right = j - pt[inner] - 1;
      if (left === 0 || right === 0) { bu++; elements.push({ id: `B${bu}`, type: "bulge", positions: pos, label: `Bulge ${bu} (${pos.length} nt)` }); }
      else { il++; elements.push({ id: `I${il}`, type: "internal", positions: pos, label: `Internal loop ${il} (${left}×${right})` }); }
    } else {
      ml++; elements.push({ id: `M${ml}`, type: "multiloop", positions: pos, label: `Multiloop ${ml} (${branches + 1} branches)` });
    }
  }

  // exterior unpaired
  const ext: number[] = [];
  for (let k = 0; k < N; ) {
    if (pt[k] > k) { k = pt[k] + 1; continue; }
    if (full[k] < 0) ext.push(k + 1);
    k++;
  }
  if (ext.length) elements.push({ id: "E1", type: "exterior", positions: ext, label: `Exterior / free ends (${ext.length} nt)` });

  // pseudoknot pairs: pairs that exist in the full table but not in the nested one
  const pk: number[] = [];
  for (let i = 0; i < N; i++) if (full[i] >= 0 && pt[i] < 0) pk.push(i + 1);
  if (pk.length) elements.push({ id: "P1", type: "pseudoknot", positions: pk, label: `Pseudoknot (${pk.length / 2} bp)` });

  return elements;
}

export function gcContent(seq: string): number {
  if (!seq.length) return 0;
  let gc = 0;
  for (const c of seq) if (c === "G" || c === "C") gc++;
  return gc / seq.length;
}
