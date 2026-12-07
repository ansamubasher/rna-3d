import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, formatDate, type Job } from "../api";
import { Topbar } from "../components/Layout";
import { Alert, ConfidenceBadge, Loading, ShareButton, StatusBadge } from "../components/common";
import { Icon } from "../components/Icon";

export function HistoryPage() {
  const nav = useNavigate();
  const [q, setQ] = useState("");
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selId, setSelId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let stop = false; let t: number | undefined;
    const load = async () => {
      try { const j = await api.jobs(q); if (!stop) { setJobs(j); setError(null); } }
      catch (e) { if (!stop) setError(e instanceof Error ? e.message : String(e)); }
      if (!stop) t = window.setTimeout(load, 3000); // keep queued / running rows fresh
    };
    const d = window.setTimeout(load, 150);
    return () => { stop = true; window.clearTimeout(d); window.clearTimeout(t); };
  }, [q]);

  const sel = jobs?.find((j) => j.jobId === selId) ?? jobs?.[0] ?? null;

  async function rerun(j: Job) {
    setBusy(true);
    try { const r = await api.rerun(j.jobId); nav(`/jobs/${r.jobId}/status`); } catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  }

  return (
    <>
      <Topbar crumbs={["Workspace", "Job queue & history"]} />
      <div className="page">
        <div className="page-head">
          <div><h1>Run history</h1><p>Every prediction, newest first. Reopen results, queue a re-run or copy a share link.</p></div>
          <Link className="btn primary" to="/"><Icon name="plus" size={16} /> New prediction</Link>
        </div>
        {error && <Alert kind="error">{error}</Alert>}
        {!jobs ? <Loading /> : jobs.length === 0 && !q ? (
          <div className="card empty">
            <Icon name="dna" size={38} />
            <h2>No runs yet</h2>
            <p>Submit an RNA sequence to start your first prediction.</p>
            <Link className="btn primary" to="/">Go to sequence input <Icon name="arrow" size={16} /></Link>
          </div>
        ) : (
          <div className="history-grid">
            <div className="card" style={{ padding: 14 }}>
              <div style={{ position: "relative", marginBottom: 12 }}>
                <input className="input" placeholder="Search by job ID, name or sequence" value={q} onChange={(e) => setQ(e.target.value)} style={{ paddingLeft: 36 }} />
                <span style={{ position: "absolute", left: 11, top: 10, color: "var(--faint)" }}><Icon name="search" size={17} /></span>
              </div>
              {jobs.length === 0 && <div className="small muted" style={{ padding: 10 }}>No runs match “{q}”.</div>}
              <div style={{ maxHeight: "calc(100vh - 300px)", overflow: "auto" }}>
                {jobs.map((j) => (
                  <div key={j.jobId} className={`run${sel?.jobId === j.jobId ? " sel" : ""}`} onClick={() => setSelId(j.jobId)} role="button" tabIndex={0} onKeyDown={(e) => e.key === "Enter" && setSelId(j.jobId)}>
                    <div><b className="mono">{j.jobId}</b> <span className="muted small">{j.name ?? ""}</span></div>
                    <StatusBadge status={j.status} />
                    <div className="small faint">{formatDate(j.submittedAt)} · {j.length} nt</div>
                    <div className="seq">{j.sequence}</div>
                  </div>
                ))}
              </div>
            </div>
            {sel && (
              <div className="card">
                <div className="card-head"><h2>Run details</h2><StatusBadge status={sel.status} /></div>
                <dl className="kv">
                  <dt>Job ID</dt><dd className="mono">{sel.jobId}</dd>
                  <dt>Name</dt><dd>{sel.name ?? "—"}</dd>
                  <dt>Status</dt><dd>{{ queued: "Queued", running: "Running", finished: "Complete", failed: "Failed" }[sel.status]}{sel.status === "failed" && ` at ${sel.failedStage}: ${sel.errorMessage}`}</dd>
                  <dt>Submitted</dt><dd>{formatDate(sel.submittedAt)}</dd>
                  <dt>Finished</dt><dd>{formatDate(sel.finishedAt)}</dd>
                  <dt>Sequence length</dt><dd>{sel.length} nucleotides</dd>
                  <dt>Confidence</dt><dd>{sel.status === "finished" ? <ConfidenceBadge level={sel.confidence} /> : "—"}</dd>
                  {sel.parentJobId && <><dt>Re-run of</dt><dd><Link to={`/jobs/${sel.parentJobId}/status`} className="mono">{sel.parentJobId}</Link></dd></>}
                  <dt>Input</dt><dd className="mono small" style={{ wordBreak: "break-all", color: "var(--muted)" }}>{sel.sequence}{sel.inputDotBracket && <><br />{sel.inputDotBracket}</>}</dd>
                </dl>
                <div className="row" style={{ marginTop: 20 }}>
                  <Link className="btn primary" to={`/jobs/${sel.jobId}/${sel.status === "finished" ? "3d" : "status"}`}><Icon name="arrow" size={16} /> Reopen</Link>
                  <button className="btn" onClick={() => rerun(sel)} disabled={busy}><Icon name="refresh" size={16} /> Re-run</button>
                  <ShareButton token={sel.shareToken} />
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </>
  );
}
