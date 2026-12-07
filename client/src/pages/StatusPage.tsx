import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, formatDate, shareUrl, type Job } from "../api";
import { Icon } from "../components/Icon";
import { Topbar } from "../components/Layout";
import { Alert, JobHeader, Loading, Spinner, copyText, usePoll, useToast } from "../components/common";

const HEADLINE: Record<Job["status"], string> = {
  queued: "Waiting in the queue",
  running: "Prediction in progress",
  finished: "Prediction complete",
  failed: "Prediction failed",
};

export function StatusPage() {
  const { id = "" } = useParams();
  const nav = useNavigate();
  const toast = useToast();
  const [busy, setBusy] = useState(false);
  const [final, setFinal] = useState(false);
  const { data: job, error } = usePoll(async () => {
    const j = await api.job(id);
    if (j.status === "finished" || j.status === "failed") setFinal(true);
    return j;
  }, [id, final], final ? null : 1200);

  if (error && !job) return (<><Topbar crumbs={["Jobs", id]} /><div className="page"><Alert kind="error">{error}</Alert><p><Link to="/history">Back to the job list</Link></p></div></>);
  if (!job) return <Loading label="Loading job…" />;

  const stages = job.stages ?? [];
  const done = stages.filter((s) => s.state === "done").length;
  const link = shareUrl(job.shareToken);

  async function rerun() {
    setBusy(true);
    try { const r = await api.rerun(job!.jobId); nav(`/jobs/${r.jobId}/status`); setFinal(false); } finally { setBusy(false); }
  }

  return (
    <>
      <Topbar crumbs={["Jobs", job.jobId, "Status"]} />
      <div className="page">
        <JobHeader job={job} active="status" />

        <div className={`status-hero ${job.status}`}>
          <div className="status-icon">
            {job.status === "finished" ? <Icon name="check" size={26} className="" /> : job.status === "failed" ? <Icon name="x" size={26} /> : <Spinner />}
          </div>
          <div style={{ flex: 1, minWidth: 0 }}>
            <h1 style={{ fontSize: 22 }}>{job.status === "failed" ? `Failed: ${job.errorMessage}` : HEADLINE[job.status]}</h1>
            <div className="muted" style={{ marginTop: 4 }}>
              {job.status === "running" && <>Now running: <b style={{ color: "var(--text)" }}>{job.currentStage}</b>. You can leave this page; processing continues on the server.</>}
              {job.status === "queued" && <>The job will start when the worker is free. You can leave this page and come back with the job link.</>}
              {job.status === "finished" && <>Finished {formatDate(job.finishedAt)}. The ranked structures, 2D view and chat are ready.</>}
              {job.status === "failed" && <>Stopped at <b style={{ color: "var(--text)" }}>{job.failedStage ?? "an unknown stage"}</b>.</>}
            </div>
            {(job.status === "running" || job.status === "queued") && <div className="progress" style={{ marginTop: 12 }}><div style={{ width: `${(done / Math.max(1, stages.length)) * 100}%` }} /></div>}
          </div>
          {job.status === "finished" && <Link className="btn primary lg" to={`/jobs/${job.jobId}/3d`}>View results <Icon name="arrow" size={17} /></Link>}
        </div>

        <div className="stats-4" style={{ marginTop: 16 }}>
          <div className="stat"><div className="k">Job ID</div><div className="v mono">{job.jobId}</div></div>
          <div className="stat"><div className="k">Sequence length</div><div className="v">{job.length} nucleotides</div></div>
          <div className="stat"><div className="k">Submitted</div><div className="v">{formatDate(job.submittedAt)}</div></div>
          <div className="stat"><div className="k">{job.status === "failed" ? "Failed at stage" : "Current stage"}</div><div className="v">{job.status === "failed" ? job.failedStage : job.status === "finished" ? "All stages done" : job.currentStage ?? "Waiting"}</div></div>
        </div>

        {job.status === "failed" && (
          <div className="card" style={{ marginTop: 16, display: "flex", alignItems: "center", gap: 16, flexWrap: "wrap" }}>
            <div style={{ flex: 1, minWidth: 240 }}>
              <h3>Recommended action</h3>
              <div style={{ marginTop: 6, fontSize: 15 }}>{job.recommendedAction}</div>
            </div>
            <button className="btn" onClick={() => nav("/", { state: { sequence: job.sequence, dotBracket: job.inputDotBracket ?? "", name: job.name ?? "" } })}>Edit and resubmit</button>
            <button className="btn primary" onClick={rerun} disabled={busy}><Icon name="refresh" size={16} /> Submit again</button>
          </div>
        )}

        <div className="card" style={{ marginTop: 16 }}>
          <div className="card-head"><h2>Pipeline stages</h2><span className="small faint">{done} of {stages.length} done</span></div>
          <div className="stepper">
            {stages.map((s) => (
              <div key={s.order} className={`step ${s.state}`}>
                <div className="n">{s.state === "done" ? <Icon name="check" size={15} /> : s.state === "failed" ? <Icon name="x" size={15} /> : s.state === "running" ? <Spinner /> : s.order}</div>
                <div className="name">{s.name}</div>
                <div className="detail">{s.state === "pending" ? (job.status === "failed" ? "Not run" : "Waiting") : s.state === "running" ? "Running…" : s.detail ?? (s.state === "failed" ? "Failed" : "Done")}</div>
              </div>
            ))}
          </div>
        </div>

        {job.status === "finished" && (job.warnings?.length ?? 0) > 0 && (
          <div style={{ marginTop: 16 }}>{job.warnings!.map((w) => <Alert key={w} kind="warn">{w}</Alert>)}</div>
        )}

        <div className="card" style={{ marginTop: 16 }}>
          <h2>Job link</h2>
          <p className="muted small" style={{ margin: "4px 0 12px" }}>Save this link to come back to the job at any time. Processing continues on the server when this page is closed.</p>
          <div className="linkbox">
            <input className="input" readOnly value={link} onFocus={(e) => e.target.select()} />
            <button className="btn" onClick={async () => toast.show((await copyText(link)) ? "Link copied" : "Copy failed — select the link and copy it")}><Icon name="copy" size={16} /> Copy</button>
          </div>
        </div>
        {toast.node}
      </div>
    </>
  );
}
