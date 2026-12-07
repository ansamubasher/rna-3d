import { useEffect, useState } from "react";
import { Link, NavLink } from "react-router-dom";
import { Icon } from "./Icon";
import type { Job, Confidence } from "../api";
import { shareUrl } from "../api";

export function StatusBadge({ status }: { status: Job["status"] }) {
  const label = { queued: "Queued", running: "Running", finished: "Complete", failed: "Failed" }[status];
  return <span className={`badge ${status}`}><span className="dot" />{label}</span>;
}

export function ConfidenceBadge({ level }: { level: Confidence | null }) {
  if (!level) return <span className="chip">No confidence</span>;
  return <span className={`badge ${level}`}><span className="dot" />{level} confidence</span>;
}

export function Alert({ kind, children }: { kind: "error" | "warn" | "info"; children: React.ReactNode }) {
  return <div className={`alert ${kind}`}><Icon name={kind === "info" ? "info" : "alert"} size={17} /><div>{children}</div></div>;
}

export function Spinner() { return <div className="spinner" />; }

export function Loading({ label = "Loading…" }: { label?: string }) {
  return <div className="empty"><div className="row" style={{ justifyContent: "center" }}><Spinner /> <span>{label}</span></div></div>;
}

let toastTimer: number | undefined;
export function useToast() {
  const [msg, setMsg] = useState<string | null>(null);
  const show = (m: string) => { setMsg(m); window.clearTimeout(toastTimer); toastTimer = window.setTimeout(() => setMsg(null), 2200); };
  const node = msg ? <div className="toast">{msg}</div> : null;
  return { show, node };
}

export async function copyText(text: string) {
  try { await navigator.clipboard.writeText(text); return true; } catch { return false; }
}

export function ShareButton({ token, className = "btn" }: { token: string; className?: string }) {
  const toast = useToast();
  return (
    <>
      <button className={className} onClick={async () => toast.show((await copyText(shareUrl(token))) ? "Share link copied" : shareUrl(token))}>
        <Icon name="link" size={16} /> Share link
      </button>
      {toast.node}
    </>
  );
}

/** Header strip + tabs shared by the job pages. */
export function JobHeader({ job, active, actions }: { job: Job; active: "status" | "3d" | "2d" | "chat"; actions?: React.ReactNode }) {
  const tab = (to: string, label: string, key: typeof active) => (
    <NavLink to={`/jobs/${job.jobId}/${to}`} className={`tab${active === key ? " active" : ""}`}>{label}</NavLink>
  );
  return (
    <>
      <div className="job-header">
        <div className="meta">
          <span>Job <b className="mono">{job.jobId}</b></span>
          {job.name && <span>Name <b>{job.name}</b></span>}
          <span>Length <b>{job.length} nt</b></span>
          <StatusBadge status={job.status} />
          {job.status === "finished" && <ConfidenceBadge level={job.confidence} />}
        </div>
        <div className="spacer" />
        {actions}
      </div>
      <div className="tabs">
        {tab("status", "Status", "status")}
        {tab("3d", "3D structure & candidates", "3d")}
        {tab("2d", "2D structure", "2d")}
        {tab("chat", "Chat", "chat")}
      </div>
    </>
  );
}

export function NotReady({ job }: { job: Job }) {
  return (
    <div className="card empty">
      <Icon name="clock" size={34} />
      <h2>Results are not available yet</h2>
      <p>{job.status === "failed" ? "This job failed, so there are no results to show." : `Job ${job.jobId} is ${job.status}. The page you asked for opens when it finishes.`}</p>
      <Link className="btn primary" to={`/jobs/${job.jobId}/status`}>Go to the status page <Icon name="arrow" size={16} /></Link>
    </div>
  );
}

export function usePoll<T>(fn: () => Promise<T>, deps: unknown[], intervalMs: number | null) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let stop = false; let t: number | undefined;
    const tick = async () => {
      try { const d = await fn(); if (!stop) { setData(d); setError(null); } }
      catch (e) { if (!stop) setError(e instanceof Error ? e.message : String(e)); }
      if (!stop && intervalMs) t = window.setTimeout(tick, intervalMs);
    };
    void tick();
    return () => { stop = true; window.clearTimeout(t); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return { data, error, setData };
}

/** Colour for p(true nucleotide) 0..1: red (low) -> amber -> teal -> blue (high). */
export function probColor(p: number): string {
  const stops: [number, [number, number, number]][] = [[0, [232, 89, 89]], [0.35, [242, 193, 78]], [0.55, [90, 212, 154]], [0.8, [74, 144, 226]]];
  const x = Math.max(0, Math.min(0.8, p));
  for (let i = 1; i < stops.length; i++) {
    if (x <= stops[i][0]) {
      const [a, ca] = stops[i - 1], [b, cb] = stops[i];
      const t = (x - a) / (b - a);
      const c = ca.map((v, k) => Math.round(v + (cb[k] - v) * t));
      return `rgb(${c[0]},${c[1]},${c[2]})`;
    }
  }
  return "rgb(74,144,226)";
}
export const PROB_GRADIENT = "linear-gradient(90deg, rgb(232,89,89) 0%, rgb(242,193,78) 44%, rgb(90,212,154) 69%, rgb(74,144,226) 100%)";

export const ELEMENT_COLORS: Record<string, string> = {
  stem: "#c98bdc", hairpin: "#f08fb4", internal: "#f2c14e", bulge: "#f59e5b", multiloop: "#5ad49a", exterior: "#8b93a7", pseudoknot: "#5fb8e0",
};
export const ELEMENT_NAMES: Record<string, string> = {
  stem: "Stems", hairpin: "Hairpin loops", internal: "Internal loops", bulge: "Bulges", multiloop: "Multiloops", exterior: "Exterior / ends", pseudoknot: "Pseudoknots",
};
