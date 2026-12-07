import { useMemo, useState } from "react";
import { useParams } from "react-router-dom";
import { Topbar } from "../components/Layout";
import { Alert, ELEMENT_COLORS, ELEMENT_NAMES, JobHeader, Loading, NotReady, copyText, useToast } from "../components/common";
import { Rna2D, pairTable } from "../components/Rna2D";
import { MolViewer } from "../components/MolViewer";
import { Icon } from "../components/Icon";
import { useResults } from "./useResults";
import type { Element } from "../api";

const TYPES = ["stem", "hairpin", "internal", "bulge", "multiloop", "exterior", "pseudoknot"] as const;

function ranges(pos: number[]) {
  const out: string[] = [];
  for (let i = 0; i < pos.length;) {
    let j = i;
    while (j + 1 < pos.length && pos[j + 1] === pos[j] + 1) j++;
    out.push(i === j ? `${pos[i]}` : `${pos[i]}–${pos[j]}`);
    i = j + 1;
  }
  return out.join(", ");
}

export function SecondaryPage() {
  const { id = "" } = useParams();
  const { job, results, error } = useResults(id);
  const [active, setActive] = useState<Set<string>>(new Set());
  const [selected, setSelected] = useState<Element | null>(null);
  const [hover3d, setHover3d] = useState<number | null>(null);
  const [hover2d, setHover2d] = useState<number | null>(null);
  const [colorBy, setColorBy] = useState<"element" | "probability">("element");
  const toast = useToast();

  const problem = useMemo(() => {
    if (!results) return null;
    const db = results.metadata.dotBracket;
    if (!db) return "No secondary structure is stored for this job.";
    if (db.length !== results.job.length) return `The dot-bracket (${db.length} characters) does not match the sequence length (${results.job.length} nt).`;
    let depth = 0;
    for (const c of db) { if ("([{<".includes(c)) depth++; else if (")]}>".includes(c)) depth--; if (depth < 0) break; }
    if (depth !== 0) return "The dot-bracket has unbalanced brackets, so it cannot be drawn.";
    return null;
  }, [results]);

  if (error) return (<><Topbar crumbs={["Jobs", id]} /><div className="page"><Alert kind="error">{error}</Alert></div></>);
  if (!job) return <Loading label="Loading job…" />;

  const counts: Record<string, number> = {};
  results?.elements.forEach((e) => { counts[e.type] = (counts[e.type] ?? 0) + 1; });
  const highlight3d = selected ? selected.positions : hover2d ? [hover2d] : results?.elements.filter((e) => active.has(e.type)).flatMap((e) => e.positions) ?? [];
  const pt = results ? pairTable(results.metadata.dotBracket) : [];

  return (
    <>
      <Topbar crumbs={["Jobs", job.jobId, "2D structure"]} />
      <div className="page">
        <JobHeader job={job} active="2d" />
        {job.status !== "finished" ? <NotReady job={job} /> : !results ? <Loading label="Loading results…" /> : problem ? (
          <Alert kind="error">{problem} Resubmit with a valid dot-bracket, or leave it empty so the structure is predicted.</Alert>
        ) : (
          <>
            <div className="ss-grid">
              <div>
                <div className="row" style={{ marginBottom: 10 }}>
                  <div className="seg">
                    <button className={colorBy === "element" ? "on" : ""} onClick={() => setColorBy("element")}>Colour by element</button>
                    <button className={colorBy === "probability" ? "on" : ""} onClick={() => setColorBy("probability")}>Colour by p(true nt)</button>
                  </div>
                  <span className="spacer" />
                  <span className="chip">{results.metadata.dotBracketSource === "user" ? "Structure: provided by you" : (results.provenance?.secondary === "viennarna" ? "Structure: predicted (ViennaRNA RNAfold)" : "Structure: predicted (RNAfold stand-in)")}</span>
                  {results.metadata.mfe != null && <span className="chip">MFE {results.metadata.mfe} kcal/mol</span>}
                </div>
                <Rna2D
                  sequence={results.job.sequence} dotBracket={results.metadata.dotBracket} elements={results.elements}
                  colorBy={colorBy} perNucleotide={results.candidates[0]?.perNucleotide}
                  activeTypes={active} selected={selected} hoverResidue={hover3d}
                  onSelect={setSelected} onHoverResidue={setHover2d}
                />
              </div>
              <div className="card" style={{ padding: 12 }}>
                <h3 style={{ padding: "6px 8px 8px" }}>Elements</h3>
                {TYPES.filter((t) => counts[t]).map((t) => (
                  <button key={t} className={`legend-item${active.has(t) ? " on" : ""}`} onClick={() => { setSelected(null); setActive((a) => { const n = new Set(a); if (n.has(t)) n.delete(t); else n.add(t); return n; }); }} aria-pressed={active.has(t)}>
                    <span className="sw" style={{ background: ELEMENT_COLORS[t] }} />
                    <span>{ELEMENT_NAMES[t]}</span>
                    <span className="cnt">{counts[t]}</span>
                  </button>
                ))}
                {!counts.pseudoknot && <div className="small faint" style={{ padding: "8px 10px" }}>No pseudoknots. The predictor does not predict them; add [ ] pairs in your own dot-bracket to show one.</div>}
                <div className="small faint" style={{ padding: "8px 10px" }}>Select element types to highlight them here and in the 3D view.</div>
              </div>
            </div>

            <div className="card" style={{ marginTop: 16 }}>
              <div className="card-head">
                <h2>Dot-bracket</h2>
                <button className="btn sm" onClick={async () => toast.show((await copyText(results.metadata.dotBracket)) ? "Dot-bracket copied" : "Copy failed")}><Icon name="copy" size={14} /> Copy</button>
              </div>
              <div className="dotbracket">
                <div className="seq">{results.job.sequence.split("").map((c, i) => <span key={i} className={selected?.positions.includes(i + 1) || hover3d === i + 1 ? "hl" : ""}>{c}</span>)}</div>
                <div>{results.metadata.dotBracket.split("").map((c, i) => <span key={i} className={selected?.positions.includes(i + 1) || hover3d === i + 1 ? "hl" : ""}>{c}</span>)}</div>
              </div>
            </div>

            <div className="grid" style={{ gridTemplateColumns: "minmax(0,1fr) minmax(0,1fr)", marginTop: 16 }}>
              <div className="card">
                <div className="card-head"><h2>Element details</h2>{selected && <button className="btn ghost sm" onClick={() => setSelected(null)}>Clear</button>}</div>
                {selected ? (
                  <div>
                    <div className="row" style={{ marginBottom: 10 }}>
                      <span className="sw" style={{ width: 14, height: 14, borderRadius: 4, background: ELEMENT_COLORS[selected.type] }} />
                      <b style={{ fontSize: 16 }}>{selected.label}</b>
                    </div>
                    <dl className="kv">
                      <dt>Type</dt><dd style={{ textTransform: "capitalize" }}>{selected.type === "exterior" ? "Exterior loop / free ends" : selected.type}</dd>
                      <dt>Positions</dt><dd className="mono">{ranges(selected.positions) || "—"}</dd>
                      <dt>Nucleotides</dt><dd className="mono" style={{ wordBreak: "break-all" }}>{selected.positions.map((p) => results.job.sequence[p - 1]).join("")}</dd>
                      {(selected.type === "stem" || selected.type === "pseudoknot") && <>
                        <dt>Base pairs</dt>
                        <dd className="mono small">{selected.positions.filter((p) => pt[p - 1] > p - 1).map((p) => `${results.job.sequence[p - 1]}${p}–${results.job.sequence[pt[p - 1]]}${pt[p - 1] + 1}`).join("  ")}</dd>
                      </>}
                      <dt>Mean p(true nt)</dt><dd>{(selected.positions.reduce((a, p) => a + (results.candidates[0]?.perNucleotide[p - 1] ?? 0), 0) / Math.max(1, selected.positions.length)).toFixed(2)}</dd>
                    </dl>
                  </div>
                ) : <div className="small muted">Click a nucleotide in the diagram or an element below to see its type and positions.</div>}
                <div className="el-list" style={{ marginTop: 14 }}>
                  {results.elements.map((e) => (
                    <div key={e.id} className={`el-row${selected?.id === e.id ? " on" : ""}`} onClick={() => setSelected(e)}>
                      <span className="sw" style={{ width: 10, height: 10, borderRadius: 3, background: ELEMENT_COLORS[e.type] }} />
                      <span>{e.label}</span>
                      <span className="spacer" />
                      <span className="small faint mono">{ranges(e.positions).slice(0, 28)}</span>
                    </div>
                  ))}
                </div>
              </div>
              <div>
                <MolViewer small pdbUrl={results.candidates[0]?.pdbUrl ?? null} style="cartoon" colorMode="nucleotide" highlight={highlight3d} onHoverResidue={setHover3d} />
                <div className="small faint" style={{ marginTop: 8 }}>Linked 3D view (top-ranked model). The selected element or hovered nucleotide is marked in 3D; hovering in 3D marks it in the 2D diagram.</div>
              </div>
            </div>
            {toast.node}
          </>
        )}
      </div>
    </>
  );
}
