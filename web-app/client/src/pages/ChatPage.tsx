import { useEffect, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import { api, ApiError, type ChatMessage } from "../api";
import { Topbar } from "../components/Layout";
import { Alert, JobHeader, Loading, NotReady, Spinner } from "../components/common";
import { Icon } from "../components/Icon";
import { useResults } from "./useResults";

const SUGGESTED = [
  "Summarise this structure in plain language.",
  "Which regions are least reliable, and why?",
  "How stable is this fold? What does the MFE mean here?",
  "Describe the stems and loops with their positions.",
  "Why was this confidence level given?",
  "Are there any binding pockets?",
];

/** Minimal formatting: **bold**, `code`, line breaks. */
function Rich({ text }: { text: string }) {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|_\([^)]*\)_)/g);
  return <>{parts.map((p, i) => p.startsWith("**") ? <b key={i}>{p.slice(2, -2)}</b> : p.startsWith("`") ? <code key={i}>{p.slice(1, -1)}</code> : p.startsWith("_(") ? <i key={i} className="faint small">{p.slice(1, -1)}</i> : <span key={i}>{p}</span>)}</>;
}

export function ChatPage() {
  const { id = "" } = useParams();
  const { job, error } = useResults(id);
  const [messages, setMessages] = useState<ChatMessage[] | null>(null);
  const [input, setInput] = useState("");
  const [pending, setPending] = useState<string | null>(null);
  const [failed, setFailed] = useState<{ question: string; message: string } | null>(null);
  const [mode, setMode] = useState<"claude" | "offline" | null>(null);
  const [confirmClear, setConfirmClear] = useState(false);
  const [emptyWarn, setEmptyWarn] = useState(false);
  const logRef = useRef<HTMLDivElement>(null);

  useEffect(() => { if (job?.status === "finished") api.chat(id).then((r) => setMessages(r.messages)).catch(() => setMessages([])); }, [id, job?.status]);
  useEffect(() => { logRef.current?.scrollTo({ top: logRef.current.scrollHeight, behavior: "smooth" }); }, [messages, pending, failed]);

  async function send(text: string) {
    const q = text.trim();
    if (!q) { setEmptyWarn(true); return; }
    setEmptyWarn(false); setFailed(null); setPending(q); setInput("");
    try {
      const r = await api.ask(id, q);
      setMessages(r.messages); setMode(r.mode);
    } catch (e) {
      setFailed({ question: q, message: e instanceof ApiError ? e.message : "The language model failed. Please retry." });
    } finally {
      setPending(null);
    }
  }

  if (error) return (<><Topbar crumbs={["Jobs", id]} /><div className="page"><Alert kind="error">{error}</Alert></div></>);
  if (!job) return <Loading label="Loading job…" />;

  return (
    <>
      <Topbar crumbs={["Jobs", job.jobId, "Chat"]} right={mode && <span className="chip">{mode === "claude" ? "Answered by Claude" : "Offline demo answers"}</span>} />
      <div className="page">
        <JobHeader job={job} active="chat" actions={job.status === "finished" && messages && messages.length > 0 && <button className="btn danger sm" onClick={() => setConfirmClear(true)}><Icon name="trash" size={14} /> Clear history</button>} />
        {job.status !== "finished" ? <NotReady job={job} /> : messages === null ? <Loading label="Loading chat…" /> : (
          <div className="card chat">
            <div className="chat-log" ref={logRef}>
              {messages.length === 0 && !pending && (
                <div className="empty" style={{ padding: "30px 10px" }}>
                  <Icon name="bot" size={34} />
                  <h2>Ask about {job.name ?? job.jobId}</h2>
                  <p>The assistant answers from this structure's metadata: sequence, length, GC content, dot-bracket, minimum free energy, elements, templates and confidence.</p>
                </div>
              )}
              {messages.map((m) => (
                <div key={m.id} className={`msg ${m.role}`}>
                  <div className="av"><Icon name={m.role === "user" ? "user" : "bot"} size={17} /></div>
                  <div className="bubble"><Rich text={m.content} /></div>
                </div>
              ))}
              {pending && (
                <>
                  <div className="msg user"><div className="av"><Icon name="user" size={17} /></div><div className="bubble">{pending}</div></div>
                  <div className="msg"><div className="av"><Icon name="bot" size={17} /></div><div className="bubble row"><Spinner /> <span className="muted">Thinking…</span></div></div>
                </>
              )}
              {failed && (
                <div className="msg" style={{ maxWidth: "100%" }}>
                  <Alert kind="error">
                    <div>{failed.message}</div>
                    <div className="row" style={{ marginTop: 8 }}>
                      <button className="btn sm" onClick={() => send(failed.question)}><Icon name="refresh" size={14} /> Retry</button>
                      <span className="small faint">Question: “{failed.question.slice(0, 80)}”</span>
                    </div>
                  </Alert>
                </div>
              )}
            </div>
            <div>
              {messages.length < 4 && (
                <div className="suggest">{SUGGESTED.map((s) => <button key={s} onClick={() => send(s)} disabled={!!pending}>{s}</button>)}</div>
              )}
              <form className="composer" onSubmit={(e) => { e.preventDefault(); void send(input); }}>
                <textarea
                  className={`textarea${emptyWarn ? " err" : ""}`} placeholder="Ask a question about this structure…" value={input}
                  onChange={(e) => { setInput(e.target.value); if (e.target.value.trim()) setEmptyWarn(false); }}
                  onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); void send(input); } }}
                  maxLength={2000} aria-label="Question"
                />
                <button className="btn primary" type="submit" style={{ height: 46 }} disabled={!!pending || !input.trim()} title={!input.trim() ? "Type a question first" : "Send"}><Icon name="send" size={16} /> Send</button>
              </form>
              {emptyWarn && <div className="small" style={{ color: "var(--red)", marginTop: 6 }}>Type a question first.</div>}
            </div>
          </div>
        )}
      </div>
      {confirmClear && (
        <div className="modal-back" onClick={() => setConfirmClear(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()} role="dialog" aria-modal="true">
            <h2>Clear chat history?</h2>
            <p className="muted">This deletes all {messages?.length ?? 0} messages for {job.jobId}. It cannot be undone.</p>
            <div className="row" style={{ justifyContent: "flex-end" }}>
              <button className="btn" onClick={() => setConfirmClear(false)}>Cancel</button>
              <button className="btn danger" onClick={async () => { const r = await api.clearChat(id); setMessages(r.messages); setConfirmClear(false); }}>Clear history</button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
