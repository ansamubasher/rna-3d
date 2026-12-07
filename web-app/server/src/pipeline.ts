/**
 * Background job runner.
 *
 * Production plan: a Celery queue with a Redis broker and CPU / GPU workers.
 * Here: an in-process queue that runs one job at a time and writes every stage
 * to job_stage_log, so the status page can poll it and users can leave and come back.
 *
 * Hybrid mode: each stage uses the project's real code through bridge.ts when it is available
 * (ViennaRNA, john search / the group's selector templates, the group's RNAPro structures for the
 * test RNAs, the gRNAde validation engine) and falls back to the demo stand-ins otherwise.
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { db, now, MODELS_DIR } from "./db.js";
import { validateInput, parseElements, gcContent, pairTable } from "./structure.js";
import { searchTemplates, hitFromChain, type TemplateHit } from "./templates.js";
import { bridgeAvailable, py } from "./bridge.js";

export const STAGES = [
  "Input validation",
  "Secondary structure",
  "Template search",
  "Template selection",
  "Structure prediction",
  "Validation & ranking",
] as const;

export const N_MODELS = 5;
const STAGE_DELAY = Number(process.env.DEMO_STAGE_DELAY_MS ?? 0);   // no artificial waiting by default
const STAGE_TIMEOUT = 60_000;
const REAL_STAGE_TIMEOUT = 15 * 60_000;            // gRNAde on CPU for long RNAs

class StageError extends Error {
  constructor(message: string, public action: string) { super(message); }
}

const queue: string[] = [];
let running = false;

function nextJobId(): string {
  const row = db.prepare("SELECT COUNT(*) AS n FROM job").get() as { n: number };
  let n = 2041 + row.n;
  while (db.prepare("SELECT 1 FROM job WHERE job_id = ?").get(`RNA-${n}`)) n++;
  return `RNA-${n}`;
}

export function createJob(sequence: string, dotBracket: string | null, name: string | null, parentJobId: string | null = null): string {
  const targetId = crypto.randomUUID();
  const jobId = nextJobId();
  db.prepare("INSERT INTO target_rna (target_id, name, sequence, sequence_length, input_dot_bracket) VALUES (?, ?, ?, ?, ?)")
    .run(targetId, name, sequence, sequence.length, dotBracket);
  db.prepare("INSERT INTO job (job_id, target_id, parent_job_id, status, share_token, submitted_at) VALUES (?, ?, ?, 'queued', ?, ?)")
    .run(jobId, targetId, parentJobId, crypto.randomBytes(12).toString("base64url"), now());
  const ins = db.prepare("INSERT INTO job_stage_log (job_id, stage_order, stage_name, state) VALUES (?, ?, ?, 'pending')");
  STAGES.forEach((s, i) => ins.run(jobId, i + 1, s));
  enqueue(jobId);
  return jobId;
}

export function enqueue(jobId: string) {
  queue.push(jobId);
  void pump();
}

/** On start-up, put back jobs that were queued or running when the server stopped. */
export function resumeUnfinished() {
  const rows = db.prepare("SELECT job_id FROM job WHERE status IN ('queued','running') ORDER BY submitted_at").all() as { job_id: string }[];
  for (const r of rows) {
    db.prepare("UPDATE job_stage_log SET state='pending', started_at=NULL, ended_at=NULL, detail=NULL WHERE job_id=? AND state != 'done'").run(r.job_id);
    db.prepare("UPDATE job SET status='queued' WHERE job_id=?").run(r.job_id);
    enqueue(r.job_id);
  }
}

async function pump() {
  if (running) return;
  running = true;
  try {
    while (queue.length) {
      const id = queue.shift()!;
      await runJob(id).catch((e) => console.error("job crashed", id, e));
    }
  } finally {
    running = false;
  }
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function stage<T>(jobId: string, order: number, fn: () => T | Promise<T>, detail?: (r: T) => string, timeoutMs = STAGE_TIMEOUT): Promise<T> {
  const name = STAGES[order - 1];
  db.prepare("UPDATE job SET current_stage=? WHERE job_id=?").run(name, jobId);
  db.prepare("UPDATE job_stage_log SET state='running', started_at=? WHERE job_id=? AND stage_order=?").run(now(), jobId, order);
  const started = Date.now();
  let timer: NodeJS.Timeout | undefined;
  try {
    const result = await Promise.race([
      (async () => { await sleep(0); return fn(); })(),
      new Promise<never>((_, rej) => { timer = setTimeout(() => rej(new StageError(`The ${name.toLowerCase()} stage timed out after ${timeoutMs / 1000} s.`, "Submit again. If it keeps timing out, try a shorter sequence.")), timeoutMs); }),
    ]);
    const left = STAGE_DELAY - (Date.now() - started);
    if (left > 0) await sleep(left);
    db.prepare("UPDATE job_stage_log SET state='done', ended_at=?, detail=? WHERE job_id=? AND stage_order=?")
      .run(now(), detail ? detail(result) : null, jobId, order);
    return result;
  } catch (e) {
    db.prepare("UPDATE job_stage_log SET state='failed', ended_at=? WHERE job_id=? AND stage_order=?").run(now(), jobId, order);
    throw Object.assign(e as Error, { stageName: name });
  } finally {
    clearTimeout(timer);
  }
}

function lowComplexity(seq: string): string | null {
  const counts: Record<string, number> = {};
  for (const c of seq) counts[c] = (counts[c] ?? 0) + 1;
  const [nt, n] = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
  return n / seq.length >= 0.85 ? `${Math.round((100 * n) / seq.length)}% ${nt}` : null;
}

// ---- shapes of bridge.py's answers
interface PyTemplates { source: "group" | "john_live"; matched: string | null; selected?: { chainId: string; score: number }[]; baseline: { chainId: string; score: number }[]; poolSize?: number; libraryChains?: number }
interface PyModel { modelIndex: number; file: string; templates: string; tm: number | null }
interface PyRnapro { source: "rnapro" | "none"; matched?: string; sets?: Record<"ours" | "baseline", { templateSource: string; models: PyModel[] }> }
interface PyCand { rank: number; file: string; perplexity: number; zScore: number; finalScore: number; perNucleotide: (number | null)[]; pdb?: string }
/**
 * Confidence thresholds re-fitted on the 141 test RNAs (server/py/fit_thresholds.py -> data/confidence_thresholds_test.json).
 * For a test RNA the thresholds fitted WITHOUT that RNA (leave-one-out) are used, so its label never comes from
 * thresholds fitted on its own result. Falls back to the engine's CASP15 thresholds when the file is missing.
 */
interface Calibration { n_targets: number; high_max_ppl: number; medium_max_ppl: number; loto_balanced_accuracy: number;
  per_target: { target_id: string; loto_high_max_ppl: number; loto_medium_max_ppl: number }[] }
const CALIB_FILE = path.resolve(process.cwd(), "data", "confidence_thresholds_test.json");
let calib: Calibration | null | undefined;
export function calibration(): Calibration | null {
  if (calib === undefined) {
    try { calib = JSON.parse(fs.readFileSync(CALIB_FILE, "utf8")) as Calibration; }
    catch { calib = null; console.log("No re-fitted thresholds found: using the engine's CASP15 thresholds"); }
  }
  return calib;
}
function thresholdsFor(chain: string | null, engine: { high: number; medium: number }) {
  const c = calibration();
  const t = c?.per_target.find((r) => r.target_id === chain);
  if (c && t) return { high: round(t.loto_high_max_ppl), medium: round(t.loto_medium_max_ppl), source: "test-loto" as const, n: c.n_targets - 1, balancedAccuracy: c.loto_balanced_accuracy };
  if (c) return { high: round(c.high_max_ppl), medium: round(c.medium_max_ppl), source: "test" as const, n: c.n_targets, balancedAccuracy: c.loto_balanced_accuracy };
  return { high: round(engine.high), medium: round(engine.medium), source: "casp15" as const, n: 13, balancedAccuracy: null };
}

interface PyValidate { checkpoint: string; thresholds: { high: number; medium: number }; sets: Record<string, { normalization: string; confidence: string; skipped: { file: string; reason: string }[]; candidates: PyCand[] }> }

const modelIndexOf = (file: string) => Number(/model_(\d+)\./.exec(path.basename(file))?.[1] ?? 0);

async function runJob(jobId: string) {
  const job = db.prepare("SELECT j.*, t.sequence, t.input_dot_bracket FROM job j JOIN target_rna t USING (target_id) WHERE job_id=?").get(jobId) as any;
  if (!job) return;
  db.prepare("UPDATE job SET status='running', started_at=COALESCE(started_at, ?) WHERE job_id=?").run(now(), jobId);
  const seq: string = job.sequence;
  const userDb: string | null = job.input_dot_bracket;
  const warnings: string[] = [];
  const real = bridgeAvailable();
  const dir = path.join(MODELS_DIR, jobId);
  fs.rmSync(dir, { recursive: true, force: true });
  fs.mkdirSync(dir, { recursive: true });
  // what was real in this run (shown on the results pages)
  const provenance = { secondary: "demo", templates: "demo", structures: "demo", engine: "demo", matchedChain: null as string | null };

  try {
    await stage(jobId, 1, () => {
      const errs = validateInput(seq, userDb);
      if (errs.length) throw new StageError(errs[0].message, "Edit the input and submit again.");
      return seq.length;
    }, (n) => `${n} nt, alphabet and brackets OK`);

    const ss = await stage(jobId, 2, async () => {
      if (userDb) return { dotBracket: userDb, mfe: null as number | null, source: "user" as const, tool: "user" };
      if (!real) throw new StageError("The real pipeline was not found on the server.", "Check that the validation engine and its Python are installed.");
      try {
        const r = await py<{ dotBracket: string; mfe: number; tool: string }>("fold", { sequence: seq }, 120_000);
        provenance.secondary = "viennarna";
        return { dotBracket: r.dotBracket, mfe: r.mfe, source: "predicted" as const, tool: r.tool };
      } catch (e) { throw new StageError(`ViennaRNA failed: ${(e as Error).message}`, "Submit again. If it keeps failing, check the server log."); }
    }, (r) => (r.source === "user" ? "User-provided dot-bracket" : `${r.tool}, MFE ${r.mfe} kcal/mol`), REAL_STAGE_TIMEOUT);
    const nPairs = pairTable(ss.dotBracket).filter((p, i) => p > i).length;
    if (nPairs === 0) warnings.push("No base pairs were found, so the models are mostly unstructured and the confidence is low.");

    const search = await stage(jobId, 3, async () => {
      const lc = lowComplexity(seq);
      if (lc) throw new StageError(`Low-complexity sequence (${lc}). Template search and structure prediction are not meaningful for it.`, "Check that the sequence was pasted correctly, or submit a different RNA.");
      const demo = searchTemplates(seq);              // only for the pool size / library counts shown
      let r: PyTemplates;
      try { r = await py<PyTemplates>("templates", { sequence: seq }, 300_000); }
      catch (e) { throw new StageError(`The template lookup failed: ${(e as Error).message}`, "Submit again. If it keeps failing, check the server log."); }
      if (r.source !== "group") throw new StageError("This sequence is not one of the test RNAs with the group's real templates and RNAPro results.", "Pick a sequence from the list on the New prediction page.");
      provenance.templates = "group";
      provenance.matchedChain = r.matched;
      return {
        ...demo,
        selected: (r.selected ?? []).map((h) => hitFromChain(seq, h.chainId, h.score, ["Group selector (LambdaRank)"])),
        baseline: r.baseline.map((h) => hitFromChain(seq, h.chainId, h.score, ["John search"])),
      };
    }, (r) => provenance.templates === "group" ? `Templates the group's pipeline used for test RNA ${provenance.matchedChain} (selector + john)`
      : provenance.templates === "john_live" ? `John search: ${r.poolSize} of ${r.libraryChains} library chains scored` : `${r.poolSize} candidates pooled from ${r.libraryChains} library chains`, REAL_STAGE_TIMEOUT);

    const selected: TemplateHit[] = await stage(jobId, 4, () => search.selected, (s) => `${s.length} templates kept`);
    const best = selected[0];
    const noCloseTemplate = !best || best.identity < 0.35;
    if (noCloseTemplate) warnings.push("No close template was found in the library. The prediction relies on the sequence alone, so expect lower accuracy.");

    // ---- 5. structures: the group's real RNAPro outputs for test RNAs
    const models = await stage(jobId, 5, async () => {
      // Real RNAPro structures only: no demo builder.
      let r: PyRnapro;
      try { r = await py<PyRnapro>("rnapro", { sequence: seq, out_dir: dir }, 120_000); }
      catch (e) { throw new StageError(`Could not load the RNAPro structures: ${(e as Error).message}`, "Submit again. If it keeps failing, check the server log."); }
      if (r.source !== "rnapro" || !r.sets) throw new StageError("No real RNAPro structures exist for this sequence.", "Pick a sequence from the list on the New prediction page.");
      provenance.structures = "rnapro";
      provenance.matchedChain = r.matched ?? provenance.matchedChain;
      return { kind: "rnapro" as const, sets: r.sets };
    }, () => `RNAPro structures of ${provenance.matchedChain} (precomputed on GPU): ${N_MODELS} + ${N_MODELS} baseline`, REAL_STAGE_TIMEOUT);

    await stage(jobId, 6, async () => {
      // ---- scores: the real gRNAde validation engine only (no demo scorer)
      type Row = { modelIndex: number; file: string; perplexity: number; z: number; final: number; perNt: number[]; tm: number | null; templates: string | null };
      let v: PyValidate;
      try { v = await py<PyValidate>("validate", { sequence: seq, ours: path.join(dir, "ours"), baseline: path.join(dir, "baseline"), out_dir: dir }, REAL_STAGE_TIMEOUT); }
      catch (e) { throw new StageError(`The validation engine failed: ${(e as Error).message}`, "Submit again. If it keeps failing, check the server log."); }
      const ours = v.sets.ours;
      if (!ours?.candidates.length) throw new StageError(`The validation engine could not score any model${ours?.skipped[0] ? ` (${ours.skipped[0].reason})` : ""}.`, "Check the server log.");
      const meta = (key: "ours" | "baseline", mi: number) => models.sets[key].models.find((m) => m.modelIndex === mi);
      const rows: Row[] = ours.candidates.map((c) => ({
        modelIndex: modelIndexOf(c.file), file: c.pdb!, perplexity: c.perplexity, z: c.zScore, final: c.finalScore,
        perNt: c.perNucleotide.map((p) => p ?? 0), tm: meta("ours", modelIndexOf(c.file))?.tm ?? null, templates: meta("ours", modelIndexOf(c.file))?.templates ?? null,
      }));
      const baseRanked = (v.sets.baseline?.candidates ?? []).map((c) => ({ perplexity: c.perplexity, tm: meta("baseline", modelIndexOf(c.file))?.tm ?? null }));
      const thresholds = thresholdsFor(provenance.matchedChain, v.thresholds);
      const rankingMethod = `gRNAde validation engine (${v.checkpoint}): teacher-forced perplexity, ${ours.normalization} within this RNA`;
      provenance.engine = "grnade";

      db.prepare("DELETE FROM prediction WHERE job_id=?").run(jobId);
      const ins = db.prepare(`INSERT INTO prediction (prediction_id, job_id, k, model_index, pdb_file_path, dot_bracket, perplexity, z_score, final_score, selector_score, baseline_score, per_nucleotide)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`);
      rows.forEach((r, i) => ins.run(crypto.randomUUID(), jobId, i + 1, r.modelIndex, r.file, ss.dotBracket, r.perplexity, round(r.z), round(r.final),
        r.perplexity, baseRanked[i]?.perplexity ?? r.perplexity, JSON.stringify(r.perNt)));

      const topPpl = rows[0].perplexity;
      let level = topPpl <= thresholds.high ? "high" : topPpl <= thresholds.medium ? "medium" : "low";
      const bands = thresholds.medium > thresholds.high ? `high ≤ ${thresholds.high}, medium ≤ ${thresholds.medium}` : `high ≤ ${thresholds.high}, otherwise low`;
      const reasons = [`top model perplexity ${topPpl.toFixed(2)} (${bands})`];
      // The label is the calibrated one only; a missing close template is reported as a warning, not by changing the label.
      if (best) reasons.push(`closest template ${best.pdbId} at ${Math.round(best.identity * 100)}% identity`);
      if (nPairs === 0) { level = "low"; reasons.push("no base pairs"); }
      const reason = reasons.join("; ").replace(/^./, (c) => c.toUpperCase());

      // metadata, elements, templates
      db.prepare("INSERT OR REPLACE INTO structure_metadata (job_id, gc_content, min_free_energy, dot_bracket, dot_bracket_source, detected_pockets) VALUES (?, ?, ?, ?, ?, NULL)")
        .run(jobId, round(gcContent(seq)), ss.mfe, ss.dotBracket, ss.source); // MFE only for the predicted fold
      db.prepare("DELETE FROM secondary_structure_element WHERE job_id=?").run(jobId);
      const insE = db.prepare("INSERT INTO secondary_structure_element (element_id, job_id, element_type, label, positions) VALUES (?, ?, ?, ?, ?)");
      for (const e of parseElements(ss.dotBracket)) insE.run(e.id, jobId, e.type, e.label, JSON.stringify(e.positions));
      db.prepare("DELETE FROM selected_template WHERE job_id=?").run(jobId);
      const insT = db.prepare("INSERT INTO selected_template (job_id, rank, chain_id, pdb_id, family, release_date, length, kmer, identity, coverage, score, found_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)");
      selected.forEach((t, i) => insT.run(jobId, i + 1, t.chainId, t.pdbId, t.family, t.release, t.length, t.kmer, t.identity, t.coverage, t.score, JSON.stringify(t.foundBy)));

      const oracleTm = rows.some((r) => r.tm != null) ? Math.max(...rows.map((r) => r.tm ?? 0)) : null;
      db.prepare("UPDATE job SET confidence_level=?, confidence_reason=?, results_json=? WHERE job_id=?").run(level, reason, JSON.stringify({
        warnings,
        rankingMethod,
        baselineTemplates: search.baseline,
        poolSize: search.poolSize,
        libraryChains: search.libraryChains,
        thresholds,
        provenance,
        modelInfo: rows.map((r) => ({ tm: r.tm, templates: r.templates })),
        baselineInfo: baseRanked.map((b) => ({ tm: b.tm })),
        bestTm: oracleTm,
        ssTool: ss.tool,
      }), jobId);
      return { topPpl, engine: provenance.engine };
    }, (p) => `${p.engine === "grnade" ? "gRNAde engine" : "Demo scorer"}: top model perplexity ${p.topPpl.toFixed(2)}`, REAL_STAGE_TIMEOUT);

    db.prepare("UPDATE job SET status='finished', current_stage=NULL, finished_at=? WHERE job_id=?").run(now(), jobId);
  } catch (e: any) {
    const action = e instanceof StageError ? e.action : "Submit again. If the problem persists, contact the maintainers.";
    db.prepare("UPDATE job SET status='failed', failed_stage=?, error_message=?, recommended_action=?, current_stage=NULL, finished_at=? WHERE job_id=?")
      .run(e.stageName ?? null, String(e.message ?? e).slice(0, 255), action, now(), jobId);
    db.prepare("UPDATE job SET results_json=? WHERE job_id=?").run(JSON.stringify({ warnings, provenance }), jobId);
  }
}

const round = (x: number) => Math.round(x * 10000) / 10000;
