/**
 * Interactive 2D secondary-structure diagram (SVG).
 * Layout: the radial loop layout used by ViennaRNA's RNAplot ("simple" layout),
 * computed from the nested (round-bracket) pairs; pseudoknot pairs are drawn as
 * dashed arcs on top. Supports zoom (wheel / buttons), pan (drag background)
 * and dragging individual nucleotides.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import type { Element } from "../api";
import { ELEMENT_COLORS, probColor } from "./common";
import { Icon } from "./Icon";

const OPEN = "([{<", CLOSE = ")]}>";

export function pairTable(db: string): number[] {
  const pt = Array(db.length).fill(-1);
  const st: number[][] = [[], [], [], []];
  for (let i = 0; i < db.length; i++) {
    const o = OPEN.indexOf(db[i]), c = CLOSE.indexOf(db[i]);
    if (o >= 0) st[o].push(i);
    else if (c >= 0) { const j = st[c].pop(); if (j !== undefined) { pt[i] = j; pt[j] = i; } }
  }
  return pt;
}

/** RNAplot simple_xy_coordinates, ported. Returns one [x, y] per nucleotide. */
function simpleLayout(db: string): [number, number][] {
  const N = db.length;
  const nested = pairTable(db.replace(/[[\]{}<>]/g, "."));
  const pt = new Int32Array(N + 3);
  pt[0] = N;
  for (let i = 0; i < N; i++) pt[i + 1] = nested[i] >= 0 ? nested[i] + 1 : 0;
  const angle = new Float64Array(N + 5);
  const PI = Math.PI, HALF = PI / 2;

  function loop(iStart: number, jStart: number) {
    let i = iStart, j = jStart;
    let count = 2, r = 0;
    const remember: number[] = [0];
    const iOld = i - 1;
    j++;
    while (i !== j) {
      const partner = pt[i];
      if (!partner || i === 0) { i++; count++; }
      else {
        count += 2;
        let k = i, l = partner;
        remember[++r] = k; remember[++r] = l;
        i = partner + 1;
        const sk = k, sl = l;
        let ladder = 0;
        do { k++; l--; ladder++; } while (pt[k] === l && k < l);
        let fill = ladder - 2;
        if (ladder >= 2) {
          angle[sk + 1 + fill] += HALF; angle[sl - 1 - fill] += HALF;
          angle[sk] += HALF; angle[sl] += HALF;
          if (ladder > 2) for (; fill >= 1; fill--) { angle[sk + fill] = PI; angle[sl - fill] = PI; }
        }
        loop(k, l);
      }
    }
    const polygon = (PI * (count - 2)) / count;
    remember[++r] = j;
    let begin = iOld < 0 ? 0 : iOld;
    for (let v = 1; v <= r; v++) {
      const diff = remember[v] - begin;
      for (let f = 0; f <= diff; f++) angle[begin + f] += polygon;
      if (v >= r) break;
      begin = remember[++v];
    }
  }
  loop(0, N + 1);

  const R = 15;
  const xy: [number, number][] = [[0, 0]];
  let alpha = 0;
  for (let i = 1; i < N; i++) {
    const [px, py] = xy[i - 1];
    xy.push([px + R * Math.cos(alpha), py + R * Math.sin(alpha)]);
    alpha += PI - angle[i + 1];
  }
  return xy;
}

interface Props {
  sequence: string;
  dotBracket: string;
  elements: Element[];
  colorBy: "element" | "probability";
  perNucleotide?: number[];
  activeTypes: Set<string>;         // legend toggles: highlight these element types
  selected?: Element | null;
  hoverResidue?: number | null;     // from the 3D view
  onSelect?: (el: Element | null) => void;
  onHoverResidue?: (r: number | null) => void;
}

export function Rna2D({ sequence, dotBracket, elements, colorBy, perNucleotide, activeTypes, selected, hoverResidue, onSelect, onHoverResidue }: Props) {
  const base = useMemo(() => simpleLayout(dotBracket), [dotBracket]);
  const [pos, setPos] = useState(base);
  useEffect(() => setPos(base), [base]);
  const pt = useMemo(() => pairTable(dotBracket), [dotBracket]);
  const nested = useMemo(() => pairTable(dotBracket.replace(/[[\]{}<>]/g, ".")), [dotBracket]);
  const elOf = useMemo(() => {
    const m: Element[] = Array(sequence.length);
    // loops first, then stems/pseudoknots override (a nucleotide is in one of those)
    for (const e of elements) for (const p of e.positions) if (!m[p - 1] || e.type === "stem" || e.type === "pseudoknot") m[p - 1] = e;
    return m;
  }, [elements, sequence.length]);

  // view box from the layout
  const bounds = useMemo(() => {
    const xs = base.map((p) => p[0]), ys = base.map((p) => p[1]);
    const pad = 30;
    return { x: Math.min(...xs) - pad, y: Math.min(...ys) - pad, w: Math.max(...xs) - Math.min(...xs) + 2 * pad, h: Math.max(...ys) - Math.min(...ys) + 2 * pad };
  }, [base]);
  const [view, setView] = useState({ k: 1, tx: 0, ty: 0 });
  useEffect(() => setView({ k: 1, tx: 0, ty: 0 }), [base]);

  const svgRef = useRef<SVGSVGElement>(null);
  const drag = useRef<{ kind: "pan" | "node"; idx?: number; sx: number; sy: number; ox: number; oy: number; moved: boolean } | null>(null);

  const toWorld = (cx: number, cy: number) => {
    const svg = svgRef.current!;
    const pt0 = svg.createSVGPoint(); pt0.x = cx; pt0.y = cy;
    const m = (svg.querySelector("g.world") as SVGGElement).getScreenCTM()!.inverse();
    const w = pt0.matrixTransform(m);
    return [w.x, w.y];
  };

  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = svg.getBoundingClientRect();
      const scale = bounds.w / rect.width > bounds.h / rect.height ? bounds.w / rect.width : bounds.h / rect.height;
      const mx = (e.clientX - rect.left) * scale, my = (e.clientY - rect.top) * scale;
      setView((v) => {
        const k = Math.min(8, Math.max(0.3, v.k * (e.deltaY < 0 ? 1.12 : 1 / 1.12)));
        return { k, tx: mx - ((mx - v.tx) * k) / v.k, ty: my - ((my - v.ty) * k) / v.k };
      });
    };
    svg.addEventListener("wheel", onWheel, { passive: false });
    return () => svg.removeEventListener("wheel", onWheel);
  }, [bounds]);

  const onPointerDown = (e: React.PointerEvent, idx?: number) => {
    e.stopPropagation();
    (e.currentTarget as globalThis.Element).setPointerCapture?.(e.pointerId);
    if (idx !== undefined) drag.current = { kind: "node", idx, sx: e.clientX, sy: e.clientY, ox: pos[idx][0], oy: pos[idx][1], moved: false };
    else drag.current = { kind: "pan", sx: e.clientX, sy: e.clientY, ox: view.tx, oy: view.ty, moved: false };
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    if (Math.abs(e.clientX - d.sx) + Math.abs(e.clientY - d.sy) > 3) d.moved = true;
    if (d.kind === "node") {
      const [wx, wy] = toWorld(e.clientX, e.clientY);
      setPos((p) => { const n = p.slice(); n[d.idx!] = [wx, wy]; return n; });
    } else {
      const svg = svgRef.current!;
      const rect = svg.getBoundingClientRect();
      const scale = Math.max(bounds.w / rect.width, bounds.h / rect.height);
      setView((v) => ({ ...v, tx: d.ox + (e.clientX - d.sx) * scale, ty: d.oy + (e.clientY - d.sy) * scale }));
    }
  };
  const onPointerUp = () => {
    const d = drag.current;
    drag.current = null;
    if (d && !d.moved) {
      if (d.kind === "node") onSelect?.(elOf[d.idx!] ?? null);
      else onSelect?.(null);
    }
  };

  const zoomBy = (f: number) => setView((v) => {
    const cx = bounds.w / 2, cy = bounds.h / 2;
    const k = Math.min(8, Math.max(0.3, v.k * f));
    return { k, tx: cx - ((cx - v.tx) * k) / v.k, ty: cy - ((cy - v.ty) * k) / v.k };
  });

  const selectedSet = new Set(selected?.positions ?? []);
  const anyFocus = activeTypes.size > 0 || selected;
  const isFocus = (i: number) => {
    if (selected) return selectedSet.has(i + 1);
    const e = elOf[i];
    return e ? activeTypes.has(e.type) : false;
  };
  const nodeColor = (i: number) => {
    if (colorBy === "probability" && perNucleotide) return probColor(perNucleotide[i]);
    const e = elOf[i];
    return e ? ELEMENT_COLORS[e.type] : "#8b93a7";
  };
  const fontSize = sequence.length > 200 ? 0 : 7.5;

  return (
    <div className="ss-canvas">
      <svg ref={svgRef} viewBox={`${bounds.x} ${bounds.y} ${bounds.w} ${bounds.h}`} preserveAspectRatio="xMidYMid meet"
        onPointerDown={(e) => onPointerDown(e)} onPointerMove={onPointerMove} onPointerUp={onPointerUp} role="img" aria-label="Secondary structure diagram">
        <g transform={`translate(${bounds.x} ${bounds.y})`}>
          <g transform={`translate(${view.tx} ${view.ty}) scale(${view.k})`}>
            <g className="world" transform={`translate(${-bounds.x} ${-bounds.y})`}>
              {/* backbone */}
              <polyline points={pos.map((p) => p.join(",")).join(" ")} fill="none" stroke="#4a4160" strokeWidth={1.6} strokeLinejoin="round" />
              {/* nested pairs */}
              {nested.map((j, i) => (j > i ? <line key={`p${i}`} x1={pos[i][0]} y1={pos[i][1]} x2={pos[j][0]} y2={pos[j][1]} stroke={anyFocus && !(isFocus(i) && isFocus(j)) ? "#3a3350" : "#b9a6d6"} strokeWidth={2.2} strokeLinecap="round" /> : null))}
              {/* pseudoknot pairs */}
              {pt.map((j, i) => {
                if (j <= i || nested[i] >= 0) return null;
                const [x1, y1] = pos[i], [x2, y2] = pos[j];
                const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
                const dx = x2 - x1, dy = y2 - y1;
                const bend = 0.25;
                return <path key={`k${i}`} d={`M${x1},${y1} Q${mx - dy * bend},${my + dx * bend} ${x2},${y2}`} fill="none" stroke={ELEMENT_COLORS.pseudoknot} strokeWidth={1.6} strokeDasharray="4 3" opacity={anyFocus && !isFocus(i) ? 0.25 : 0.9} />;
              })}
              {/* nucleotides */}
              {pos.map(([x, y], i) => {
                const dim = anyFocus && !isFocus(i);
                const hov = hoverResidue === i + 1;
                return (
                  <g key={i} transform={`translate(${x} ${y})`} style={{ cursor: "pointer" }}
                    onPointerDown={(e) => onPointerDown(e, i)} onPointerEnter={() => onHoverResidue?.(i + 1)} onPointerLeave={() => onHoverResidue?.(null)}>
                    <circle r={hov ? 8.5 : 6.4} fill={nodeColor(i)} opacity={dim ? 0.22 : 1} stroke={hov || (selected && selectedSet.has(i + 1)) ? "#fff" : "#0b0a10"} strokeWidth={hov ? 2 : 1.2} />
                    {fontSize > 0 && <text y={2.7} textAnchor="middle" fontSize={fontSize} fontWeight={700} fill="#140f1a" opacity={dim ? 0.4 : 1} style={{ pointerEvents: "none" }}>{sequence[i]}</text>}
                    {(i === 0 || (i + 1) % 10 === 0) && <text x={0} y={-10} textAnchor="middle" fontSize={6.5} fill="#8a809e" style={{ pointerEvents: "none" }}>{i === 0 ? "5′" : i + 1}</text>}
                    <title>{`${sequence[i]}${i + 1}${pt[i] >= 0 ? ` · paired with ${sequence[pt[i]]}${pt[i] + 1}` : ""}${elOf[i] ? ` · ${elOf[i].label}` : ""}${perNucleotide ? ` · p=${perNucleotide[i].toFixed(2)}` : ""}`}</title>
                  </g>
                );
              })}
            </g>
          </g>
        </g>
      </svg>
      <div style={{ position: "absolute", right: 12, top: 12, display: "flex", gap: 6 }}>
        <button className="btn sm" onClick={() => zoomBy(1.25)} aria-label="Zoom in"><Icon name="zoomin" size={15} /></button>
        <button className="btn sm" onClick={() => zoomBy(0.8)} aria-label="Zoom out"><Icon name="zoomout" size={15} /></button>
        <button className="btn sm" onClick={() => { setView({ k: 1, tx: 0, ty: 0 }); setPos(base); }} aria-label="Reset layout"><Icon name="reset" size={15} /> Reset</button>
      </div>
      <div className="small faint" style={{ position: "absolute", left: 12, bottom: 10 }}>Scroll to zoom · drag the background to pan · drag a nucleotide to move it · click to inspect</div>
    </div>
  );
}
