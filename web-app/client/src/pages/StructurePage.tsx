import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Icon } from "../components/Icon";
import { Topbar } from "../components/Layout";
import { Alert, ConfidenceBadge, JobHeader, Loading, NotReady, ShareButton } from "../components/common";
import { MolViewer, type ColorMode, type ReprStyle } from "../components/MolViewer";
import { useResults } from "./useResults";
import type { Results, Template } from "../api";

const CONF_COPY = {
  high: { color: "var(--green)", bg: "rgba(90,212,154,0.12)" },
  medium: { color: "var(--amber)", bg: "rgba(242,193,78,0.12)" },
  low: { color: "var(--red)", bg: "rgba(242,120,120,0.12)" },
};

export function StructurePage() {
  const { id = "" } = useParams();
  const { job, results, error } = useResults(id);
  const [sel, setSel] = useState(1);
  const [style, setStyle] = useState<ReprStyle>("cartoon");
  const [color, setColor] = useState<ColorMode>("probability");
  const [reset, setReset] = useState(0);
  const [showBaseline, setShowBaseline] = useState(false);

  if (error) return (<><Topbar crumbs={["Jobs", id]} /><div className="page"><Alert kind="error">{error}</Alert></div></>);
  if (!job) return <Loading label="Loading job…" />;
  const cand = results?.candidates.find((c) => c.rank === sel) ?? results?.candidates[0];

  return (
    <>
      <Topbar crumbs={["Jobs", job.jobId, "3D structure"]} right={<ShareButton token={job.shareToken} className="btn sm" />} />
      <div className="page">
        <JobHeader job={job} active="3d" actions={cand && <a className="btn primary" href={`${cand.pdbUrl}?download=1`}><Icon name="download" size={16} /> Download PDB (rank {cand.rank})</a>} />
        {job.status !== "finished" ? <NotReady job={job} /> : !results || !cand ? <Loading label="Loading results…" /> : (
          <>
            {results.warnings.length > 0 && <div style={{ marginBottom: 16 }}>{results.warnings.map((w) => <Alert key={w} kind="warn">{w}</Alert>)}</div>}
            <div className="viewer-grid">
              <div>
                <MolViewer
                  pdbUrl={cand.pdbUrl} style={style} colorMode={color} resetSignal={reset}
                  toolbar={<>
                    <div className="seg">
                      {(["cartoon", "ball-and-stick", "surface"] as ReprStyle[]).map((s) => <button key={s} className={style === s ? "on" : ""} onClick={() => setStyle(s)}>{s === "ball-and-stick" ? "Ball & stick" : s[0].toUpperCase() + s.slice(1)}</button>)}
                    </div>
                    <div className="seg">
                      {([["probability", "p(true nt)"], ["rainbow", "Rainbow"], ["nucleotide", "Nucleotide"]] as [ColorMode, string][]).map(([k, l]) => <button key={k} className={color === k ? "on" : ""} onClick={() => setColor(k)}>{l}</button>)}
                    </div>
                    <span className="spacer" />
                    <button className="btn sm" onClick={() => setReset((r) => r + 1)}><Icon name="reset" size={14} /> Reset view</button>
                  </>}
                />
                <div className="small faint" style={{ marginTop: 8 }}>
                  Showing rank {cand.rank} (model {cand.modelIndex} from the predictor). Drag to rotate, scroll to zoom, right-drag to pan.
                  {results.provenance.structures === "rnapro"
                    ? <>Real RNAPro prediction for test RNA <b>{results.provenance.matchedChain}</b> (precomputed on GPU{cand.templates ? `, templates ${cand.templates}` : ""}). Colour = gRNAde p(true nt).</>
                    : <>Demo model: a coarse structure (P, C4′, C1′ and base atoms per nucleotide) built from the secondary structure, not an RNAPro output. RNAPro needs a data-centre GPU; real RNAPro structures are shown for the 141 test RNAs.</>}
                </div>
              </div>

              <div>
                <ConfidenceCard results={results} />
                <div className="card">
                  <div className="card-head"><h2>Ranked candidates</h2><span className="chip">top {results.candidates.length}</span></div>
                  <p className="small muted" style={{ marginTop: -6 }}>
                    Ranked by {results.provenance.engine === "grnade" ? "the gRNAde validation engine's" : "demo"} perplexity (lower is better), z-scored within this RNA. Δ compares each model with the same rank from the baseline run ({results.provenance.structures === "rnapro" ? "RNAPro with john's templates" : "baseline templates"}).
                    {results.bestTm != null && <> <b>TM</b> = TM-score against the experimental structure (known for test RNAs only, never used for ranking); best of the 5: {results.bestTm.toFixed(3)}.</>}
                  </p>
                  {results.candidates.map((c) => {
                    const delta = c.perplexity - c.baselinePerplexity;
                    return (
                      <div key={c.rank} className={`cand${c.rank === cand.rank ? " sel" : ""}`} onClick={() => setSel(c.rank)} role="button" tabIndex={0} onKeyDown={(e) => e.key === "Enter" && setSel(c.rank)}>
                        <div className="rk">{c.rank}</div>
                        <div>
                          <div style={{ fontWeight: 600 }}>Model {c.modelIndex}{c.rank === 1 && <span className="chip" style={{ marginLeft: 8 }}>top-ranked</span>}</div>
                          <div className="small muted num">ppl {c.perplexity.toFixed(3)} · z {c.zScore.toFixed(2)} · score {c.finalScore.toFixed(2)}{c.tm != null && <> · <b title="TM-score vs the experimental structure">TM {c.tm.toFixed(3)}</b></>}</div>
                        </div>
                        <div style={{ textAlign: "right" }}>
                          <div className={`small num delta ${delta <= 0 ? "good" : "bad"}`} title="Perplexity difference vs the baseline model of the same rank (negative = better)">{delta <= 0 ? "▼" : "▲"} {Math.abs(delta).toFixed(3)}</div>
                          <div className="small faint num">base {c.baselinePerplexity.toFixed(3)}</div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            <div className="card" style={{ marginTop: 16 }}>
              <div className="card-head">
                <div>
                  <h2>Templates used</h2>
                  <div className="small muted">
                    {results.provenance.templates === "group"
                      ? <>The templates the group's pipeline used for {results.provenance.matchedChain}: the LambdaRank selector's five, and john's search as the baseline.</>
                      : results.provenance.templates === "john_live"
                        ? <>Baseline: john's search run live over {results.libraryChains.toLocaleString()} training chains ({results.poolSize} scored). Selector tab: a demo stand-in (the LambdaRank selector needs all ten search methods' features).</>
                        : <>{results.poolSize} candidates pooled from {results.libraryChains.toLocaleString()} library chains (training split). The selector kept the top {results.templates.length}.</>}
                  </div>
                </div>
                <div className="seg">
                  <button className={!showBaseline ? "on" : ""} onClick={() => setShowBaseline(false)}>Selector</button>
                  <button className={showBaseline ? "on" : ""} onClick={() => setShowBaseline(true)}>Baseline search</button>
                </div>
              </div>
              <TemplateTable rows={showBaseline ? results.baselineTemplates : results.templates}
                scoreLabel={showBaseline ? (results.provenance.templates === "demo" ? null : "John score") : (results.provenance.templates === "group" ? null : "Selector score")} />
              {results.templates.length === 0 && <Alert kind="warn">No templates were found for this sequence. The prediction relies on the sequence alone.</Alert>}
            </div>
            <div className="row" style={{ marginTop: 16 }}>
              <Link className="btn" to={`/jobs/${job.jobId}/2d`}><Icon name="graph" size={16} /> Open the 2D structure</Link>
              <Link className="btn" to={`/jobs/${job.jobId}/chat`}><Icon name="chat" size={16} /> Ask about this structure</Link>
            </div>
          </>
        )}
      </div>
    </>
  );
}

function thresholdNote(t: Results["thresholds"]) {
  const acc = t.balancedAccuracy != null ? `; balanced accuracy ${Math.round(t.balancedAccuracy * 100)}% in leave-one-out tests, chance 33%` : "";
  if (t.source === "test-loto") return `Thresholds fitted on the other ${t.n} test RNAs, not on this one${acc}`;
  if (t.source === "test") return `Thresholds fitted on ${t.n} test RNAs${acc}`;
  return "Thresholds fitted on 13 CASP15 targets";
}

function ConfidenceCard({ results }: { results: Results }) {
  const level = results.job.confidence ?? "low";
  const c = CONF_COPY[level];
  return (
    <div className="card" style={{ marginBottom: 16 }}>
      <div className="conf-card">
        <div className="conf-ring" style={{ color: c.color, background: c.bg, boxShadow: `inset 0 0 0 2px ${c.color}` }}>{level}</div>
        <div style={{ minWidth: 0 }}>
          <div className="row"><h2>Confidence</h2><ConfidenceBadge level={results.job.confidence} /></div>
          <div className="small muted" style={{ marginTop: 6 }}>{results.job.confidenceReason}.</div>
          <div className="small faint" style={{ marginTop: 6 }}>
            {thresholdNote(results.thresholds)}: high ≤ {results.thresholds.high}, {results.thresholds.medium > results.thresholds.high ? `medium ≤ ${results.thresholds.medium}, otherwise low` : "otherwise low (the fitted medium band is empty)"}. Treat the label as a coarse guide.
          </div>
        </div>
      </div>
    </div>
  );
}

function TemplateTable({ rows, scoreLabel }: { rows: Template[]; scoreLabel: string | null }) {
  const showScore = scoreLabel != null;
  if (!rows.length) return null;
  return (
    <div style={{ overflowX: "auto" }}>
      <table className="table">
        <thead><tr><th>#</th><th>PDB chain</th><th>Family</th><th>Released</th><th className="num">Length</th><th className="num">Identity</th><th className="num">3-mer sim.</th><th className="num">Coverage</th>{showScore && <th className="num">{scoreLabel}</th>}<th>Found by</th></tr></thead>
        <tbody>
          {rows.map((t, i) => (
            <tr key={t.chainId}>
              <td className="num">{i + 1}</td>
              <td><a href={`https://www.rcsb.org/structure/${t.pdbId}`} target="_blank" rel="noreferrer" className="mono">{t.chainId}</a></td>
              <td className="num">{t.family}</td>
              <td>{t.release ?? "—"}</td>
              <td className="num">{t.length}</td>
              <td className="num">{(t.identity * 100).toFixed(0)}%</td>
              <td className="num">{t.kmer.toFixed(2)}</td>
              <td className="num">{(t.coverage * 100).toFixed(0)}%</td>
              {showScore && <td className="num">{t.score.toFixed(3)}</td>}
              <td className="small muted">{t.foundBy.join(", ") || "Sequence identity"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
