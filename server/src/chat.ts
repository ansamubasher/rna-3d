/**
 * Chat with structure (FR-18): a hosted language model (Claude) answers
 * questions using the structure's metadata as context. If no Anthropic
 * credentials are configured, a small offline responder answers from the same
 * metadata so the demo still works; the UI labels which one replied.
 */
import Anthropic from "@anthropic-ai/sdk";
import { db, now } from "./db.js";

const MODEL = process.env.CHAT_MODEL ?? "claude-opus-5-5";
let client: Anthropic | null = null;

export interface ChatContext {
  jobId: string; sequence: string; length: number; gcContent: number; dotBracket: string; dotBracketSource: string;
  mfe: number | null; pockets: string | null; confidence: string | null; confidenceReason: string | null;
  topPerplexity: number | null; templates: { pdbId: string; identity: number }[];
  elements: { label: string; positions: number[] }[];
  provenance: { secondary: string; templates: string; structures: string; engine: string; matchedChain: string | null };
  ssTool: string | null; bestTm: number | null; topTm: number | null;
}

/** One line per stage: what actually ran for this job. */
function provenanceText(c: ChatContext): string {
  const p = c.provenance;
  return [
    `secondary structure: ${c.dotBracketSource === "user" ? "provided by the user" : p.secondary === "viennarna" ? `real (${c.ssTool ?? "ViennaRNA RNAfold"})` : "demo folder (RNAfold stand-in)"}`,
    `templates: ${p.templates === "group" ? `real (the group pipeline's selector and john templates for test RNA ${p.matchedChain})` : p.templates === "john_live" ? "baseline = real john search; selector = demo stand-in" : "demo search (2 of 10 methods)"}`,
    `3D structures: ${p.structures === "rnapro" ? `real RNAPro predictions (precomputed on GPU) for test RNA ${p.matchedChain}` : "demo builder (coarse model from the secondary structure, NOT RNAPro)"}`,
    `ranking and confidence: ${p.engine === "grnade" ? "real gRNAde validation engine" : "demo scorer, not gRNAde"}`,
  ].join("; ");
}

export function loadContext(jobId: string): ChatContext | null {
  const j = db.prepare(`SELECT j.job_id, j.status, j.confidence_level, j.confidence_reason, j.results_json, t.sequence, m.gc_content, m.min_free_energy, m.dot_bracket, m.dot_bracket_source, m.detected_pockets
    FROM job j JOIN target_rna t USING (target_id) LEFT JOIN structure_metadata m ON m.job_id = j.job_id WHERE j.job_id = ?`).get(jobId) as any;
  if (!j || j.status !== "finished") return null;
  const top = db.prepare("SELECT perplexity FROM prediction WHERE job_id=? AND k=1").get(jobId) as any;
  const templates = db.prepare("SELECT pdb_id, identity FROM selected_template WHERE job_id=? ORDER BY rank").all(jobId) as any[];
  const elements = db.prepare("SELECT label, positions FROM secondary_structure_element WHERE job_id=?").all(jobId) as any[];
  return {
    jobId, sequence: j.sequence, length: j.sequence.length, gcContent: j.gc_content, dotBracket: j.dot_bracket,
    dotBracketSource: j.dot_bracket_source, mfe: j.min_free_energy, pockets: j.detected_pockets,
    confidence: j.confidence_level, confidenceReason: j.confidence_reason, topPerplexity: top?.perplexity ?? null,
    templates: templates.map((t) => ({ pdbId: t.pdb_id, identity: t.identity })),
    elements: elements.map((e) => ({ label: e.label, positions: JSON.parse(e.positions) })),
    ...(() => {
      const x = JSON.parse(j.results_json ?? "{}");
      return {
        provenance: x.provenance ?? { secondary: "demo", templates: "demo", structures: "demo", engine: "demo", matchedChain: null },
        ssTool: x.ssTool ?? null, bestTm: x.bestTm ?? null, topTm: x.modelInfo?.[0]?.tm ?? null,
      };
    })(),
  };
}

const SYSTEM = `You are the structure assistant of an RNA 3D structure prediction web application (a final-year research project).
You answer questions about ONE predicted RNA structure, using only the metadata provided in the <structure> block of the conversation, plus general RNA biology knowledge.

Facts about the system you may need:
- Pipeline: template search (ten methods) -> learned LambdaRank template selector -> RNAPro (frozen) predicts 5 structures -> a gRNAde-based validation engine ranks them by perplexity and gives a low/medium/high confidence label.
- Some stages may run as demo stand-ins in this deployment (RNAPro needs a data-centre GPU, so real RNAPro structures exist only for the project's 141 test RNAs). The "provenance" line of the <structure> block says, for this job, which stages ran the real code and which were stand-ins. Say so when the answer depends on it.
- tm_score lines (test RNAs only) compare a model with the experimental structure; they were never used for ranking.
- Binding-pocket detection is planned for a later phase; if pockets are "not available", say that rather than inventing pockets.

Rules: be concise (a short paragraph or a few bullets). Cite nucleotide positions (1-based) when useful. Never invent numbers that are not in the metadata; if something is unknown, say so. This is a research aid, not medical advice.`;

function contextBlock(c: ChatContext): string {
  return `<structure>
job_id: ${c.jobId}
sequence (${c.length} nt): ${c.sequence}
gc_content: ${(c.gcContent * 100).toFixed(1)}%
provenance: ${provenanceText(c)}
dot_bracket (${c.dotBracketSource === "user" ? "provided by the user" : c.provenance.secondary === "viennarna" ? `predicted by ${c.ssTool ?? "ViennaRNA RNAfold"}` : "predicted by the demo folder, RNAfold stand-in"}): ${c.dotBracket}
minimum_free_energy: ${c.mfe ?? "not available"} kcal/mol
elements: ${c.elements.map((e) => `${e.label} [${compress(e.positions)}]`).join("; ")}
detected_pockets: ${c.pockets ?? "not available (pocket detection is planned for FYP-2)"}
confidence: ${c.confidence} (${c.confidenceReason})
top_model_perplexity: ${c.topPerplexity}${c.topTm != null ? `\ntm_score_of_top_model: ${c.topTm}\ntm_score_best_of_5: ${c.bestTm}` : ""}
selected_templates: ${c.templates.map((t) => `${t.pdbId} (${Math.round(t.identity * 100)}% identity)`).join(", ") || "none"}
</structure>`;
}

export function compress(pos: number[]): string {
  const out: string[] = [];
  for (let i = 0; i < pos.length; ) {
    let j = i;
    while (j + 1 < pos.length && pos[j + 1] === pos[j] + 1) j++;
    out.push(i === j ? `${pos[i]}` : `${pos[i]}-${pos[j]}`);
    i = j + 1;
  }
  return out.join(",");
}

export class ChatError extends Error {}

/** Returns the assistant's reply and which responder produced it. */
export async function answer(ctx: ChatContext, history: { role: string; content: string }[], question: string): Promise<{ text: string; mode: "claude" | "offline" }> {
  const messages: Anthropic.Beta.BetaMessageParam[] = [
    { role: "user", content: contextBlock(ctx) },
    { role: "assistant", content: "I have the structure's metadata. What would you like to know?" },
    ...history.map((m) => ({ role: m.role as "user" | "assistant", content: m.content })),
    { role: "user", content: question },
  ];
  try {
    client ??= new Anthropic({ timeout: 60_000, maxRetries: 1 });
    const res = await client.beta.messages.create({
      model: MODEL,
      max_tokens: 16000,
      system: SYSTEM,
      output_config: { effort: "low" },
      betas: ["server-side-fallback-2026-07-01"],
      fallbacks: "default",
      messages,
    });
    if (res.stop_reason === "refusal") throw new ChatError("The assistant declined to answer this question. Try rephrasing it.");
    const text = res.content.filter((b) => b.type === "text").map((b) => (b as Anthropic.Beta.BetaTextBlock).text).join("").trim();
    if (!text) throw new ChatError("The assistant returned an empty answer. Please retry.");
    return { text, mode: "claude" };
  } catch (e) {
    if (e instanceof ChatError) throw e;
    if (e instanceof Anthropic.AuthenticationError || (e instanceof Error && /api ?key|authentication|credentials/i.test(e.message) && !(e instanceof Anthropic.APIError))) {
      return { text: offlineAnswer(ctx, question), mode: "offline" };
    }
    if (e instanceof Anthropic.RateLimitError) throw new ChatError("The language model is busy (rate limited). Please retry in a moment.");
    if (e instanceof Anthropic.APIConnectionTimeoutError) throw new ChatError("The language model timed out. Please retry.");
    if (e instanceof Anthropic.APIConnectionError) throw new ChatError("Could not reach the language model. Check the connection and retry.");
    if (e instanceof Anthropic.APIError) throw new ChatError(`The language model returned an error (${e.status ?? "unknown"}). Please retry.`);
    throw new ChatError("The language model failed unexpectedly. Please retry.");
  }
}

/** Offline fallback: answers from the metadata with simple rules. */
function offlineAnswer(c: ChatContext, q: string): string {
  const s = q.toLowerCase();
  const stems = c.elements.filter((e) => e.label.startsWith("Stem"));
  const pairs = c.dotBracket.split("").filter((x) => x === "(").length + c.dotBracket.split("").filter((x) => x === "[").length;
  const note = "\n\n_(Offline demo answer — set ANTHROPIC_API_KEY on the server to use the hosted language model.)_";
  if (/gc|guanine|cytosine/.test(s)) return `The GC content is ${(c.gcContent * 100).toFixed(1)}% over ${c.length} nucleotides. ${c.gcContent > 0.55 ? "That is fairly GC-rich, which usually means more stable helices." : c.gcContent < 0.4 ? "That is AU-rich, so helices are likely less stable." : "That is a moderate GC content."}${note}`;
  if (/energy|mfe|stab/.test(s)) return c.mfe != null ? `The minimum free energy of the ${c.dotBracketSource === "user" ? "structure" : "predicted secondary structure"} is ${c.mfe} kcal/mol (${c.provenance.secondary === "viennarna" ? c.ssTool ?? "ViennaRNA RNAfold" : "demo folder, an RNAfold stand-in"}). More negative means more stable.${note}` : `No minimum free energy is available for this job.${note}`;
  if (/pocket|bind|drug|ligand|small molecule/.test(s)) return `No binding pockets are available yet: pocket detection and small-molecule screening are planned for FYP-2.${note}`;
  if (/confiden|reliab|trust|accura/.test(s)) return `Confidence is **${c.confidence}**: ${c.confidenceReason}. ${c.provenance.engine === "grnade" ? `This comes from the gRNAde validation engine${c.provenance.structures === "rnapro" ? ` scoring real RNAPro models${c.topTm != null ? `; the top model's TM-score against the experimental structure is ${c.topTm}` : ""}` : ", but the models it scored come from the demo builder, not RNAPro"}.` : "In demo mode this comes from a stand-in scorer, not gRNAde."}${note}`;
  if (/template|pdb|similar/.test(s)) return c.templates.length ? `The selected templates are ${c.templates.map((t) => `${t.pdbId} (${Math.round(t.identity * 100)}%)`).join(", ")}.${note}` : `No templates were selected for this sequence.${note}`;
  if (/length|long|how many nucleotide/.test(s)) return `The RNA is ${c.length} nucleotides long.${note}`;
  if (/stem|helix|loop|hairpin|structure|fold|pair|dot/.test(s)) return `The structure has ${pairs} base pairs in ${stems.length} stem(s). Elements: ${c.elements.map((e) => `${e.label} at ${compress(e.positions)}`).join("; ")}.\n\nDot-bracket: \`${c.dotBracket}\`${note}`;
  return `This ${c.length}-nt RNA has ${(c.gcContent * 100).toFixed(1)}% GC, ${pairs} base pairs in ${stems.length} stem(s), MFE ${c.mfe ?? "n/a"} kcal/mol and ${c.confidence} confidence. Ask about its stems and loops, stability, GC content, templates or confidence.${note}`;
}

export function history(jobId: string) {
  return db.prepare("SELECT message_id AS id, role, content, created_at AS createdAt FROM chat_message WHERE job_id=? ORDER BY message_id").all(jobId) as { id: number; role: string; content: string; createdAt: string }[];
}

export function saveMessage(jobId: string, role: "user" | "assistant", content: string) {
  db.prepare("INSERT INTO chat_message (job_id, role, content, created_at) VALUES (?, ?, ?, ?)").run(jobId, role, content, now());
}
