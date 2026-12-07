/**
 * SQLite store (Node's built-in node:sqlite). The tables follow the web-app
 * part of the ER diagram in the report (Fig 4.16): TargetRNA, Job, JobStageLog,
 * Prediction, StructureMetadata, SecondaryStructureElement, SelectedTemplate and
 * ChatMessage. PostgreSQL + SQLAlchemy is the production plan; SQLite keeps the
 * demo self-contained.
 */
import { DatabaseSync } from "node:sqlite";
import fs from "node:fs";
import path from "node:path";

const DIR = path.resolve(process.cwd(), "storage");
fs.mkdirSync(DIR, { recursive: true });
export const MODELS_DIR = path.join(DIR, "models");
fs.mkdirSync(MODELS_DIR, { recursive: true });

export const db = new DatabaseSync(path.join(DIR, "demo.sqlite"));
db.exec(`
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS target_rna (
  target_id TEXT PRIMARY KEY,
  name TEXT,
  sequence TEXT NOT NULL,
  sequence_length INTEGER NOT NULL,
  input_dot_bracket TEXT
);
CREATE TABLE IF NOT EXISTS job (
  job_id TEXT PRIMARY KEY,
  target_id TEXT NOT NULL REFERENCES target_rna(target_id),
  parent_job_id TEXT REFERENCES job(job_id),
  status TEXT NOT NULL,              -- queued, running, finished, failed
  current_stage TEXT,
  failed_stage TEXT,
  error_message TEXT,
  recommended_action TEXT,
  confidence_level TEXT,             -- low, medium, high
  confidence_reason TEXT,
  share_token TEXT NOT NULL UNIQUE,
  submitted_at TEXT NOT NULL,
  started_at TEXT,
  finished_at TEXT,
  results_json TEXT                  -- ranked candidates, templates, warnings (demo)
);
CREATE TABLE IF NOT EXISTS job_stage_log (
  job_id TEXT NOT NULL REFERENCES job(job_id),
  stage_order INTEGER NOT NULL,
  stage_name TEXT NOT NULL,
  state TEXT NOT NULL,               -- pending, running, done, failed
  detail TEXT,
  started_at TEXT,
  ended_at TEXT,
  PRIMARY KEY (job_id, stage_order)
);
CREATE TABLE IF NOT EXISTS prediction (
  prediction_id TEXT PRIMARY KEY,
  job_id TEXT NOT NULL REFERENCES job(job_id),
  k INTEGER NOT NULL,                -- rank among the top-k (1-5)
  model_index INTEGER NOT NULL,      -- order produced by the predictor
  pdb_file_path TEXT NOT NULL,
  dot_bracket TEXT,
  perplexity REAL,
  z_score REAL,
  final_score REAL,
  selector_score REAL,
  baseline_score REAL,
  per_nucleotide TEXT                -- JSON array of p(true nucleotide)
);
CREATE TABLE IF NOT EXISTS structure_metadata (
  job_id TEXT PRIMARY KEY REFERENCES job(job_id),
  gc_content REAL NOT NULL,
  min_free_energy REAL,
  dot_bracket TEXT,
  dot_bracket_source TEXT,           -- user or predicted
  detected_pockets TEXT
);
CREATE TABLE IF NOT EXISTS secondary_structure_element (
  element_id TEXT NOT NULL,
  job_id TEXT NOT NULL REFERENCES job(job_id),
  element_type TEXT NOT NULL,
  label TEXT NOT NULL,
  positions TEXT NOT NULL,
  PRIMARY KEY (job_id, element_id)
);
CREATE TABLE IF NOT EXISTS selected_template (
  job_id TEXT NOT NULL REFERENCES job(job_id),
  rank INTEGER NOT NULL,
  chain_id TEXT NOT NULL,
  pdb_id TEXT NOT NULL,
  family INTEGER,
  release_date TEXT,
  length INTEGER,
  kmer REAL, identity REAL, coverage REAL, score REAL,
  found_by TEXT,
  PRIMARY KEY (job_id, rank)
);
CREATE TABLE IF NOT EXISTS chat_message (
  message_id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT NOT NULL REFERENCES job(job_id),
  role TEXT NOT NULL,                -- user or assistant
  content TEXT NOT NULL,
  created_at TEXT NOT NULL
);
`);

export const now = () => new Date().toISOString();
