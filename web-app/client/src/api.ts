export type JobStatus = "queued" | "running" | "finished" | "failed";
export type Confidence = "low" | "medium" | "high";

export interface Stage { order: number; name: string; state: "pending" | "running" | "done" | "failed"; detail: string | null; startedAt: string | null; endedAt: string | null }

export interface Job {
  jobId: string; name: string | null; status: JobStatus; currentStage: string | null; failedStage: string | null;
  errorMessage: string | null; recommendedAction: string | null; confidence: Confidence | null; confidenceReason: string | null;
  shareToken: string; submittedAt: string; startedAt: string | null; finishedAt: string | null; parentJobId: string | null;
  length: number; sequence: string; inputDotBracket: string | null;
  stages?: Stage[]; warnings?: string[];
}

export interface Candidate {
  rank: number; modelIndex: number; perplexity: number; zScore: number; finalScore: number; baselinePerplexity: number; perNucleotide: number[]; pdbUrl: string;
  /** TM-score vs the experimental structure (test RNAs only; never used for ranking) */
  tm: number | null; baselineTm: number | null; templates: string | null;
}
export interface Provenance { secondary: "viennarna" | "demo"; templates: "group" | "john_live" | "demo"; structures: "rnapro" | "demo"; engine: "grnade" | "demo"; matchedChain: string | null }
export interface Template { rank?: number; chainId: string; pdbId: string; family: number; release: string | null; length: number; kmer: number; identity: number; coverage: number; score: number; foundBy: string[] }
export interface Element { id: string; type: "stem" | "hairpin" | "internal" | "bulge" | "multiloop" | "exterior" | "pseudoknot"; label: string; positions: number[] }

export interface Results {
  job: Job;
  candidates: Candidate[];
  metadata: { gcContent: number; mfe: number | null; dotBracket: string; dotBracketSource: "user" | "predicted"; pockets: string | null };
  elements: Element[];
  templates: Template[];
  baselineTemplates: Template[];
  warnings: string[];
  rankingMethod: string;
  /** test-loto: re-fitted on the other test RNAs (leave-one-out); test: on all test RNAs; casp15: the engine's original fit */
  thresholds: { high: number; medium: number; source?: "test-loto" | "test" | "casp15"; n?: number; balancedAccuracy?: number | null };
  poolSize: number;
  libraryChains: number;
  provenance: Provenance;
  bestTm: number | null;
  ssTool: string | null;
}

/** A test RNA with real RNAPro results (the only sequences the site accepts). */
export interface TestRna { id: string; sequence: string; length: number }

export interface ChatMessage { id: number; role: "user" | "assistant"; content: string; createdAt: string }

export class ApiError extends Error {
  status: number; body: any;
  constructor(status: number, message: string, body: any) { super(message); this.status = status; this.body = body; }
}

async function call<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, { ...init, headers: { "content-type": "application/json", ...(init?.headers ?? {}) } });
  } catch {
    throw new ApiError(0, "Cannot reach the server. Is the API running?", null);
  }
  const body = await res.json().catch(() => null);
  if (!res.ok && !body && (res.status === 502 || res.status === 504)) throw new ApiError(res.status, "Cannot reach the API server. Is it running?", null);
  if (!res.ok) throw new ApiError(res.status, body?.error ?? body?.errors?.[0]?.message ?? `Request failed (${res.status})`, body);
  return body as T;
}

export const api = {
  config: () => call<{ mode: "demo" | "hybrid"; maxLength: number; minLength: number; stages: string[]; libraryChains: number; chatModel: string }>("/api/config"),
  submit: (sequence: string, dotBracket: string | null, name: string | null) =>
    call<{ jobId: string }>("/api/jobs", { method: "POST", body: JSON.stringify({ sequence, dotBracket, name }) }),
  testRnas: () => call<TestRna[]>("/api/test-rnas"),
  jobs: (q = "") => call<Job[]>(`/api/jobs?q=${encodeURIComponent(q)}`),
  job: (id: string) => call<Job>(`/api/jobs/${encodeURIComponent(id)}`),
  results: (id: string) => call<Results>(`/api/jobs/${encodeURIComponent(id)}/results`),
  rerun: (id: string) => call<{ jobId: string }>(`/api/jobs/${encodeURIComponent(id)}/rerun`, { method: "POST" }),
  share: (token: string) => call<{ jobId: string }>(`/api/share/${encodeURIComponent(token)}`),
  chat: (id: string) => call<{ available: boolean; messages: ChatMessage[] }>(`/api/jobs/${encodeURIComponent(id)}/chat`),
  ask: (id: string, message: string) => call<{ mode: "claude" | "offline"; messages: ChatMessage[] }>(`/api/jobs/${encodeURIComponent(id)}/chat`, { method: "POST", body: JSON.stringify({ message }) }),
  clearChat: (id: string) => call<{ messages: ChatMessage[] }>(`/api/jobs/${encodeURIComponent(id)}/chat`, { method: "DELETE" }),
};

export const shareUrl = (token: string) => `${window.location.origin}/share/${token}`;

export function formatDate(iso: string | null) {
  if (!iso) return "—";
  return new Date(iso).toLocaleString(undefined, { day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
}

const LAST = "foldscope:lastJob";
export const lastJob = {
  get: () => { try { return localStorage.getItem(LAST); } catch { return null; } },
  set: (id: string) => { try { localStorage.setItem(LAST, id); } catch { /* storage unavailable */ } },
};
