import fs from "node:fs";
import path from "node:path";
try { process.loadEnvFile(path.resolve(process.cwd(), ".env")); } catch { /* no .env */ }

import express from "express";
import { db } from "./db.js";
import { cleanSequence, validateInput, MAX_LENGTH, MIN_LENGTH } from "./structure.js";
import { createJob, resumeUnfinished, STAGES, DEMO_THRESHOLDS } from "./pipeline.js";
import { librarySize } from "./templates.js";
import { bridgeAvailable } from "./bridge.js";
import { findTestRna, testRnas } from "./testset.js";
import * as chat from "./chat.js";

const app = express();
app.use(express.json({ limit: "200kb" }));

const jobSummary = (j: any) => ({
  jobId: j.job_id, name: j.name, status: j.status, currentStage: j.current_stage, failedStage: j.failed_stage,
  errorMessage: j.error_message, recommendedAction: j.recommended_action, confidence: j.confidence_level,
  confidenceReason: j.confidence_reason, shareToken: j.share_token, submittedAt: j.submitted_at,
  startedAt: j.started_at, finishedAt: j.finished_at, parentJobId: j.parent_job_id,
  length: j.sequence_length, sequence: j.sequence, inputDotBracket: j.input_dot_bracket,
});

const getJob = (id: string) => db.prepare("SELECT j.*, t.name, t.sequence, t.sequence_length, t.input_dot_bracket FROM job j JOIN target_rna t USING (target_id) WHERE job_id=?").get(id) as any;

app.get("/api/config", (_req, res) => {
  res.json({ mode: bridgeAvailable() ? "hybrid" : "demo", maxLength: MAX_LENGTH, minLength: MIN_LENGTH, stages: STAGES, thresholds: DEMO_THRESHOLDS, libraryChains: librarySize(), chatModel: process.env.CHAT_MODEL ?? "claude-opus-5-5" });
});

app.post("/api/jobs", (req, res) => {
  const sequence = cleanSequence(String(req.body?.sequence ?? ""));
  const dotBracket = req.body?.dotBracket ? String(req.body.dotBracket).replace(/\s+/g, "") : null;
  const name = req.body?.name ? String(req.body.name).slice(0, 80) : null;
  const errors = validateInput(sequence, dotBracket);
  if (errors.length) return res.status(422).json({ errors });
  if (!bridgeAvailable()) return res.status(503).json({ errors: [{ field: "sequence", message: "The real pipeline (validation engine and its Python) was not found on the server, so no prediction can be run." }] });
  const t = findTestRna(sequence);
  if (!t) return res.status(422).json({ errors: [{ field: "sequence", message: `This sequence is not one of the ${testRnas().length} test RNAs that have real RNAPro results. Pick one from the list.` }] });
  res.status(201).json({ jobId: createJob(sequence, dotBracket, name ?? t.id) });
});

app.get("/api/test-rnas", (_req, res) => {
  res.json(testRnas());
});

app.get("/api/jobs", (req, res) => {
  const q = String(req.query.q ?? "").trim().toUpperCase();
  const rows = db.prepare(`SELECT j.*, t.name, t.sequence, t.sequence_length, t.input_dot_bracket FROM job j JOIN target_rna t USING (target_id)
    WHERE (j.status != 'finished' OR json_extract(j.results_json, '$.provenance.structures') = 'rnapro')
      AND (? = '' OR UPPER(j.job_id) LIKE '%' || ? || '%' OR UPPER(COALESCE(t.name,'')) LIKE '%' || ? || '%' OR t.sequence LIKE '%' || ? || '%')
    ORDER BY j.submitted_at DESC LIMIT 200`).all(q, q, q, q);
  res.json(rows.map(jobSummary));
});

app.get("/api/jobs/:id", (req, res) => {
  const j = getJob(req.params.id);
  if (!j) return res.status(404).json({ error: `Job ${req.params.id} was not found.` });
  const stages = db.prepare("SELECT stage_order AS 'order', stage_name AS name, state, detail, started_at AS startedAt, ended_at AS endedAt FROM job_stage_log WHERE job_id=? ORDER BY stage_order").all(j.job_id);
  const extra = j.results_json ? JSON.parse(j.results_json) : {};
  res.json({ ...jobSummary(j), stages, warnings: extra.warnings ?? [] });
});

app.get("/api/share/:token", (req, res) => {
  const j = db.prepare("SELECT job_id FROM job WHERE share_token=?").get(req.params.token) as any;
  if (!j) return res.status(404).json({ error: "This share link is not valid." });
  res.json({ jobId: j.job_id });
});

app.get("/api/jobs/:id/results", (req, res) => {
  const j = getJob(req.params.id);
  if (!j) return res.status(404).json({ error: `Job ${req.params.id} was not found.` });
  if (j.status !== "finished") return res.status(409).json({ error: "Results are not available yet.", status: j.status });
  const extra = JSON.parse(j.results_json ?? "{}");
  const preds = db.prepare("SELECT * FROM prediction WHERE job_id=? ORDER BY k").all(j.job_id) as any[];
  const meta = db.prepare("SELECT * FROM structure_metadata WHERE job_id=?").get(j.job_id) as any;
  const elements = db.prepare("SELECT element_id AS id, element_type AS type, label, positions FROM secondary_structure_element WHERE job_id=?").all(j.job_id) as any[];
  const templates = db.prepare("SELECT * FROM selected_template WHERE job_id=? ORDER BY rank").all(j.job_id) as any[];
  res.json({
    job: jobSummary(j),
    candidates: preds.map((p, i) => ({
      tm: extra.modelInfo?.[i]?.tm ?? null, templates: extra.modelInfo?.[i]?.templates ?? null, baselineTm: extra.baselineInfo?.[i]?.tm ?? null,
      rank: p.k, modelIndex: p.model_index, perplexity: p.perplexity, zScore: p.z_score, finalScore: p.final_score,
      baselinePerplexity: p.baseline_score, perNucleotide: JSON.parse(p.per_nucleotide), pdbUrl: `/api/jobs/${j.job_id}/models/${p.k}.pdb`,
    })),
    metadata: { gcContent: meta.gc_content, mfe: meta.min_free_energy, dotBracket: meta.dot_bracket, dotBracketSource: meta.dot_bracket_source, pockets: meta.detected_pockets },
    elements: elements.map((e) => ({ ...e, positions: JSON.parse(e.positions) })),
    templates: templates.map((t) => ({ rank: t.rank, chainId: t.chain_id, pdbId: t.pdb_id, family: t.family, release: t.release_date, length: t.length, kmer: t.kmer, identity: t.identity, coverage: t.coverage, score: t.score, foundBy: JSON.parse(t.found_by) })),
    baselineTemplates: extra.baselineTemplates ?? [],
    warnings: extra.warnings ?? [],
    rankingMethod: extra.rankingMethod,
    thresholds: extra.thresholds,
    poolSize: extra.poolSize,
    libraryChains: extra.libraryChains,
    provenance: extra.provenance ?? { secondary: "demo", templates: "demo", structures: "demo", engine: "demo", matchedChain: null },
    bestTm: extra.bestTm ?? null,
    ssTool: extra.ssTool ?? null,
  });
});

app.get("/api/jobs/:id/models/:k.pdb", (req, res) => {
  const p = db.prepare("SELECT pdb_file_path FROM prediction WHERE job_id=? AND k=?").get(req.params.id, Number(req.params.k)) as any;
  if (!p || !fs.existsSync(p.pdb_file_path)) return res.status(404).json({ error: "Model not found." });
  if (req.query.download) res.attachment(`${req.params.id}_model_${req.params.k}.pdb`);
  res.setHeader("Content-Type", "chemical/x-pdb; charset=utf-8");
  res.send(fs.readFileSync(p.pdb_file_path, "utf8"));
});

app.post("/api/jobs/:id/rerun", (req, res) => {
  const j = getJob(req.params.id);
  if (!j) return res.status(404).json({ error: `Job ${req.params.id} was not found.` });
  res.status(201).json({ jobId: createJob(j.sequence, j.input_dot_bracket, j.name, j.job_id) });
});

// ---- chat ----
app.get("/api/jobs/:id/chat", (req, res) => {
  const j = getJob(req.params.id);
  if (!j) return res.status(404).json({ error: `Job ${req.params.id} was not found.` });
  res.json({ available: j.status === "finished", messages: chat.history(j.job_id) });
});

app.post("/api/jobs/:id/chat", async (req, res) => {
  const question = String(req.body?.message ?? "").trim();
  if (!question) return res.status(422).json({ error: "Type a question first." });
  if (question.length > 2000) return res.status(422).json({ error: "Questions are limited to 2,000 characters." });
  const ctx = chat.loadContext(req.params.id);
  if (!ctx) return res.status(409).json({ error: "Chat is available once the job has finished." });
  const prior = chat.history(ctx.jobId).slice(-20);
  try {
    const { text, mode } = await chat.answer(ctx, prior, question);
    chat.saveMessage(ctx.jobId, "user", question);
    chat.saveMessage(ctx.jobId, "assistant", text);
    res.json({ mode, messages: chat.history(ctx.jobId) });
  } catch (e) {
    res.status(502).json({ error: e instanceof Error ? e.message : "The language model failed.", retryable: true });
  }
});

app.delete("/api/jobs/:id/chat", (req, res) => {
  db.prepare("DELETE FROM chat_message WHERE job_id=?").run(req.params.id);
  res.json({ messages: [] });
});

// ---- built client (production) ----
const dist = path.resolve(process.cwd(), "..", "client", "dist");
if (fs.existsSync(dist)) {
  app.use(express.static(dist));
  app.get(/^\/(?!api).*/, (_req, res) => res.sendFile(path.join(dist, "index.html")));
}

const PORT = Number(process.env.API_PORT ?? 8787);
app.listen(PORT, () => {
  console.log(`RNA 3D demo API on http://localhost:${PORT}`);
  resumeUnfinished();
});
