import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { api, ApiError, formatDate, type Job, type TestRna } from "../api";
import { cleanSequence, validate, MAX_LENGTH, type FieldError } from "../validation";
import { Icon } from "../components/Icon";
import { Topbar } from "../components/Layout";
import { Alert, StatusBadge } from "../components/common";

export function SubmitPage() {
  const nav = useNavigate();
  const loc = useLocation() as { state?: { sequence?: string; dotBracket?: string; name?: string } };
  const [raw, setRaw] = useState(loc.state?.sequence ?? "");
  const [name, setName] = useState(loc.state?.name ?? "");
  const [showDb, setShowDb] = useState(!!loc.state?.dotBracket);
  const [dbRaw, setDbRaw] = useState(loc.state?.dotBracket ?? "");
  const [touched, setTouched] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [serverErrors, setServerErrors] = useState<FieldError[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const [over, setOver] = useState(false);
  const [recent, setRecent] = useState<Job[]>([]);
  const fileRef = useRef<HTMLInputElement>(null);

  const [tests, setTests] = useState<TestRna[] | null>(null);
  const [testsError, setTestsError] = useState<string | null>(null);
  const [filter, setFilter] = useState("");

  useEffect(() => { api.jobs().then((j) => setRecent(j.slice(0, 4))).catch(() => {}); }, []);
  useEffect(() => { api.testRnas().then(setTests).catch((e) => setTestsError(e instanceof Error ? e.message : "Could not load the list.")); }, []);

  const sequence = useMemo(() => cleanSequence(raw), [raw]);
  const dotBracket = showDb ? dbRaw.replace(/\s+/g, "") : "";
  const match = useMemo(() => tests?.find((t) => t.sequence === sequence), [tests, sequence]);
  const errors = useMemo(() => {
    const errs = validate(sequence, dotBracket || null);
    if (!errs.length && tests && sequence && !match)
      errs.push({ field: "sequence", message: `Only the ${tests.length} test RNAs with real RNAPro results can be submitted. Pick one from the list on the right.` });
    return errs;
  }, [sequence, dotBracket, tests, match]);
  const shown = useMemo(() => {
    const q = filter.trim().toUpperCase();
    return (tests ?? []).filter((t) => !q || t.id.toUpperCase().includes(q) || t.sequence.includes(q.replace(/T/g, "U")));
  }, [tests, filter]);
  const visibleErrors = touched || raw ? [...errors, ...serverErrors] : [];
  const seqErr = visibleErrors.find((e) => e.field === "sequence");
  const dbErr = visibleErrors.find((e) => e.field === "dotBracket");
  const badPos = visibleErrors.filter((e) => e.field === "sequence" && e.position).map((e) => e.position! - 1);

  async function readFile(f: File) {
    setFileError(null);
    setFileName(f.name);
    if (f.size > 200_000) { setFileError(`"${f.name}" is too large (${Math.round(f.size / 1024)} KB). Upload a text or FASTA file under 200 KB.`); return; }
    try {
      const text = await f.text();
      if (!text.trim() || /[\u0000-\u0008\u000E-\u001F]/.test(text)) throw new Error("unreadable");
      const lines = text.split(/\r?\n/);
      const header = lines.find((l) => l.startsWith(">"));
      // a dot-bracket line in the file (as RNAfold writes it) is picked up too
      const dbLine = lines.find((l) => /^[.()[\]{}<>]+(\s+\(.*\))?\s*$/.test(l.trim()) && l.trim().length > 4);
      const seqText = lines.filter((l) => l !== dbLine).join("\n");
      setRaw(seqText.trim());
      if (header && !name) setName(header.slice(1).trim().slice(0, 80));
      if (dbLine) { setShowDb(true); setDbRaw(dbLine.trim().split(/\s+/)[0]); }
      setTouched(true);
    } catch {
      setFileError(`The file "${f.name}" could not be read. Upload a plain-text (.txt) or FASTA (.fa, .fasta) file.`);
    }
  }

  async function submit(e?: React.FormEvent) {
    e?.preventDefault();
    setTouched(true);
    setServerErrors([]);
    if (errors.length) return;
    setSubmitting(true);
    try {
      const { jobId } = await api.submit(sequence, dotBracket || null, name.trim() || null);
      nav(`/jobs/${jobId}/status`);
    } catch (err) {
      if (err instanceof ApiError && err.body?.errors) setServerErrors(err.body.errors);
      else setServerErrors([{ field: "sequence", message: err instanceof Error ? err.message : "Submission failed." }]);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <>
      <Topbar crumbs={["Workspace", "New prediction"]} />
      <div className="page">
        <div className="page-head">
          <div>
            <h1>Choose a test RNA</h1>
            <p>Only real results are shown: the site accepts the project's test RNAs that have RNAPro structures computed on GPU by the group, scored here by the gRNAde validation engine. Pick one from the list, or paste or upload its sequence.</p>
          </div>
        </div>
        <form className="submit-grid" onSubmit={submit} noValidate>
          <div>
            <div className="card">
              <label className="field" htmlFor="name">Name <span className="faint">(optional)</span></label>
              <input id="name" className="input" placeholder="e.g. tRNA-Phe, riboswitch aptamer…" value={name} onChange={(e) => setName(e.target.value)} maxLength={80} />

              <div className="row" style={{ marginTop: 18, marginBottom: 7 }}>
                <label className="field" htmlFor="seq" style={{ margin: 0 }}>RNA sequence</label>
                <span className="spacer" />
                <span className={`counter${sequence.length > MAX_LENGTH ? " over" : ""}`}>{sequence.length} / {MAX_LENGTH} nt</span>
              </div>
              <textarea
                id="seq" className={`textarea${seqErr ? " err" : ""}`} rows={6} spellCheck={false}
                placeholder={"GGGAAAUCCCGCAGGCGAUUUCCC…\nFASTA headers (>name) and line breaks are fine; T is read as U."}
                value={raw} onChange={(e) => { setRaw(e.target.value); setServerErrors([]); }} onBlur={() => setTouched(true)}
                aria-invalid={!!seqErr} aria-describedby="seq-err"
              />
              {seqErr && (
                <div id="seq-err" style={{ marginTop: 10 }}>
                  <Alert kind="error">{seqErr.message}</Alert>
                  {badPos.length > 0 && (
                    <div className="seq-preview" style={{ marginTop: 8 }}>
                      {sequence.slice(Math.max(0, badPos[0] - 30), badPos[0])}
                      <span className="bad">{sequence[badPos[0]]}</span>
                      {sequence.slice(badPos[0] + 1, badPos[0] + 30)}
                    </div>
                  )}
                </div>
              )}

              <div
                className={`dropzone${over ? " over" : ""}`} style={{ marginTop: 16 }}
                onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
                onDrop={(e) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files[0]; if (f) void readFile(f); }}
                onClick={() => fileRef.current?.click()} role="button" tabIndex={0}
                onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") fileRef.current?.click(); }}
              >
                <div className="ico"><Icon name="upload" size={22} /></div>
                <div>
                  <div style={{ fontWeight: 600 }}>Drag and drop a file here, or <span style={{ color: "var(--accent)" }}>browse</span></div>
                  <div className="small muted">Plain text (.txt) or FASTA (.fa, .fasta). A dot-bracket line in the file is read too.{fileName && !fileError ? ` Loaded: ${fileName}` : ""}</div>
                </div>
                <input ref={fileRef} type="file" accept=".txt,.fa,.fasta,.fna,text/plain" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) void readFile(f); e.target.value = ""; }} />
              </div>
              {fileError && <div style={{ marginTop: 10 }}><Alert kind="error">{fileError}</Alert></div>}

              <div style={{ marginTop: 18 }}>
                {!showDb ? (
                  <button type="button" className="btn ghost" onClick={() => setShowDb(true)}><Icon name="plus" size={16} /> Add an optional dot-bracket structure</button>
                ) : (
                  <>
                    <div className="row" style={{ marginBottom: 7 }}>
                      <label className="field" htmlFor="db" style={{ margin: 0 }}>Dot-bracket structure <span className="faint">(optional)</span></label>
                      <span className="spacer" />
                      <span className={`counter${dotBracket && dotBracket.length !== sequence.length ? " over" : ""}`}>{dotBracket.length} / {sequence.length}</span>
                      <button type="button" className="btn ghost sm" onClick={() => { setShowDb(false); setDbRaw(""); }}>Remove</button>
                    </div>
                    <textarea id="db" className={`textarea${dbErr ? " err" : ""}`} rows={3} spellCheck={false} placeholder="((((....))))  — use [ ] { } < > for pseudoknots" value={dbRaw} onChange={(e) => setDbRaw(e.target.value)} aria-invalid={!!dbErr} />
                    {dbErr && <div style={{ marginTop: 10 }}><Alert kind="error">{dbErr.message}</Alert></div>}
                  </>
                )}
              </div>

              <div className="row" style={{ marginTop: 22, justifyContent: "flex-end" }}>
                <span className="small faint">Checked before submission: A/C/G/U only, {MAX_LENGTH} nt maximum, matching and balanced brackets.</span>
                <button className="btn primary lg" type="submit" disabled={submitting || (touched && errors.length > 0)}>
                  {submitting ? "Submitting…" : "Submit prediction"} <Icon name="arrow" size={17} />
                </button>
              </div>
            </div>
          </div>

          <div>
            <div className="card">
              <div className="card-head"><h3>Test RNAs with real results</h3><span className="small faint">{tests ? `${shown.length} of ${tests.length}` : ""}</span></div>
              <input className="input" placeholder="Search by ID (e.g. 4QEI) or sequence" value={filter} onChange={(e) => setFilter(e.target.value)} style={{ marginTop: 10 }} />
              {testsError && <div style={{ marginTop: 10 }}><Alert kind="error">{testsError}</Alert></div>}
              {!tests && !testsError && <div className="small muted" style={{ marginTop: 10 }}>Loading…</div>}
              {tests?.length === 0 && <div style={{ marginTop: 10 }}><Alert kind="error">No RNAPro results were found on the server.</Alert></div>}
              <div style={{ marginTop: 12, maxHeight: 420, overflowY: "auto" }}>
                {shown.map((t) => (
                  <button type="button" key={t.id} className={`example${match?.id === t.id ? " selected" : ""}`} aria-pressed={match?.id === t.id}
                    onClick={() => { setRaw(t.sequence); setName(t.id); setShowDb(false); setDbRaw(""); setTouched(true); setFileError(null); setServerErrors([]); }}>
                    <div className="t">{t.id} <span className="faint small">· {t.length} nt</span></div>
                    <div className="s">{t.sequence}</div>
                  </button>
                ))}
              </div>
            </div>
            <div className="card">
              <div className="card-head"><h3>Last runs</h3><Link to="/history" className="small">All runs</Link></div>
              {recent.length === 0 && <div className="small muted">No runs yet. Your submissions will appear here.</div>}
              {recent.map((j) => (
                <Link key={j.jobId} to={`/jobs/${j.jobId}/${j.status === "finished" ? "3d" : "status"}`} className="recent">
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div style={{ fontWeight: 600 }} className="mono">{j.jobId}</div>
                    <div className="small faint" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{j.name ?? `${j.length} nt`} · {formatDate(j.submittedAt)}</div>
                  </div>
                  <StatusBadge status={j.status} />
                </Link>
              ))}
            </div>
          </div>
        </form>
      </div>
    </>
  );
}
