/**
 * The project's test RNAs that have real RNAPro outputs (precomputed on Kaggle GPUs by the group).
 * Only these sequences can be submitted, so every result shown on the site is real:
 * no demo folder, no demo 3D builder, no demo scorer.
 *
 * Mirrors bridge.py's test_match(): a target counts only when both RNAPro runs (selector and john)
 * have its structures.
 */
import fs from "node:fs";
import path from "node:path";
import { VE_DIR } from "./bridge.js";

export interface TestRna { id: string; sequence: string; length: number }

const OUT = path.join(VE_DIR, "kaggle", "outputs");
const RUNS = ["selector", "john"];

let cache: TestRna[] | null = null;

export function testRnas(): TestRna[] {
  if (cache) return cache;
  const csv = path.join(OUT, "ve-rnapro-inputs", "subset_all.csv");
  if (!fs.existsSync(csv)) { cache = []; return cache; }
  const [header, ...lines] = fs.readFileSync(csv, "utf8").trim().split(/\r?\n/);
  const cols = header.split(",");
  const iId = cols.indexOf("target_id"), iSeq = cols.indexOf("sequence");
  cache = lines
    .map((l) => l.split(","))
    .map((c) => ({ id: c[iId], sequence: c[iSeq].trim().toUpperCase().replace(/T/g, "U") }))
    .filter((r) => RUNS.every((t) => fs.existsSync(path.join(OUT, `alizeh-rnapro-run-${t}-test`, `cif_${t}_test`, `${r.id}_sample_0_new.cif`))))
    .map((r) => ({ ...r, length: r.sequence.length }))
    .sort((a, b) => a.length - b.length || a.id.localeCompare(b.id));
  console.log(`Test RNAs with real RNAPro results: ${cache.length}`);
  return cache;
}

export function findTestRna(sequence: string): TestRna | undefined {
  return testRnas().find((r) => r.sequence === sequence);
}
