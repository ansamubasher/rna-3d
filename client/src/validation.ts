// Mirrors server/src/structure.ts so errors show before submission.
export const MAX_LENGTH = 500;
export const MIN_LENGTH = 10;
const OPEN = "([{<";
const CLOSE = ")]}>";

export interface FieldError { field: "sequence" | "dotBracket"; message: string; position?: number }

export function cleanSequence(raw: string): string {
  return raw.split(/\r?\n/).filter((l) => !l.trim().startsWith(">")).join("").replace(/\s+/g, "").toUpperCase().replace(/T/g, "U");
}

export function validate(sequence: string, dotBracket: string | null): FieldError[] {
  const errors: FieldError[] = [];
  if (!sequence) return [{ field: "sequence", message: "Enter an RNA sequence or upload a file." }];
  for (let i = 0; i < sequence.length; i++) {
    if (!"ACGU".includes(sequence[i])) {
      errors.push({ field: "sequence", position: i + 1, message: `Position ${i + 1} contains an invalid character "${sequence[i]}". Only A, C, G and U are allowed.` });
      break;
    }
  }
  if (sequence.length > MAX_LENGTH) errors.push({ field: "sequence", message: `The sequence is ${sequence.length} nucleotides long. The maximum is ${MAX_LENGTH}.` });
  else if (sequence.length < MIN_LENGTH) errors.push({ field: "sequence", message: `The sequence is ${sequence.length} nucleotides long. The minimum is ${MIN_LENGTH}.` });
  if (dotBracket) {
    if (dotBracket.length !== sequence.length) errors.push({ field: "dotBracket", message: `The dot-bracket has ${dotBracket.length} characters but the sequence has ${sequence.length} nucleotides. They must be the same length.` });
    const stacks: number[][] = [[], [], [], []];
    for (let i = 0; i < dotBracket.length; i++) {
      const c = dotBracket[i];
      const o = OPEN.indexOf(c), cl = CLOSE.indexOf(c);
      if (o >= 0) stacks[o].push(i);
      else if (cl >= 0) {
        if (!stacks[cl].length) return [...errors, { field: "dotBracket", position: i + 1, message: `Position ${i + 1} has a closing "${c}" with no matching opening bracket.` }];
        stacks[cl].pop();
      } else if (c !== ".") return [...errors, { field: "dotBracket", position: i + 1, message: `Position ${i + 1} contains an invalid character "${c}". Use . ( ) [ ] { } < > only.` }];
    }
    for (let t = 0; t < 4; t++) if (stacks[t].length) {
      const p = stacks[t][stacks[t].length - 1] + 1;
      return [...errors, { field: "dotBracket", position: p, message: `Position ${p} has an opening "${OPEN[t]}" that is never closed.` }];
    }
  }
  return errors;
}

export const EXAMPLES = [
  { name: "Test-set RNA 4QEI_C (real RNAPro)", sequence: "GCGCCGCUGGUGUAGUGGUAUCAUGCAAGAUUCCCAUUCUUGCGACCCGGGUUCGAUUCCCGGGCGGCG", dotBracket: "" },
  { name: "tRNA-Phe (yeast)", sequence: "GCGGAUUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUCUGGAGGUCCUGUGUUCGAUCCACAGAAUUCGCACCA", dotBracket: "" },
  {
    name: "Pseudoknot (user dot-bracket)",
    sequence: "GCGGCGAACCUGCUACGCCGCAAAGGCAGGA",
    dotBracket: "((((((..[[[[[..))))))....]]]]].",
  },
  { name: "SARS-CoV-2 stem-loop", sequence: "AUUAAAGGUUUAUACCUUCCCAGGUAACAAACCAACCAACUUUCGAUCUCUUGUAGAUCUGUUCUC", dotBracket: "" },
  { name: "Low-complexity (fails)", sequence: "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAGCAAAAAAAAAA", dotBracket: "" },
];
