import { useEffect, useRef, useState } from "react";
import { PluginContext } from "molstar/lib/mol-plugin/context";
import { DefaultPluginSpec } from "molstar/lib/mol-plugin/spec";
import type { ColorTheme } from "molstar/lib/mol-theme/color";
import { Bond, StructureElement, StructureProperties, StructureSelection, type Structure } from "molstar/lib/mol-model/structure";
import type { Location } from "molstar/lib/mol-model/location";
import { Script } from "molstar/lib/mol-script/script";
import { Color } from "molstar/lib/mol-util/color";
import type { ColorTypeLocation } from "molstar/lib/mol-geo/geometry/color-data";
import { Icon } from "./Icon";
import { PROB_GRADIENT } from "./common";

export type ReprStyle = "cartoon" | "ball-and-stick" | "surface";
export type ColorMode = "probability" | "rainbow" | "nucleotide";

// Colour stops must match probColor() in common.tsx
const STOPS: [number, number][] = [[0, 0xe85959], [0.35, 0xf2c14e], [0.55, 0x5ad49a], [0.8, 0x4a90e2]];
function probToColor(p: number): Color {
  const x = Math.max(0, Math.min(0.8, p));
  for (let i = 1; i < STOPS.length; i++) {
    if (x <= STOPS[i][0]) return Color.interpolate(Color(STOPS[i - 1][1]), Color(STOPS[i][1]), (x - STOPS[i - 1][0]) / (STOPS[i][0] - STOPS[i - 1][0]));
  }
  return Color(STOPS[STOPS.length - 1][1]);
}

/** Colours each nucleotide by p(true nucleotide), stored as B-factor (0-100) in the model files. */
const ProbabilityTheme: ColorTheme.Provider<{}, "p-true-nucleotide", ColorTypeLocation> = {
  name: "p-true-nucleotide",
  label: "p(true nucleotide)",
  category: "Validation",
  factory: (_ctx, props) => {
    const color = (location: Location): Color => {
      if (StructureElement.Location.is(location)) return probToColor(StructureProperties.atom.B_iso_or_equiv(location) / 100);
      if (Bond.isLocation(location)) {
        const l = StructureElement.Location.create(location.aStructure, location.aUnit, location.aUnit.elements[location.aIndex]);
        return probToColor(StructureProperties.atom.B_iso_or_equiv(l) / 100);
      }
      return Color(0x888888);
    };
    return { factory: ProbabilityTheme.factory, granularity: "group", color, props, description: "Per-nucleotide p(true nucleotide) from the validation engine" };
  },
  getParams: () => ({}),
  defaultValues: {},
  isApplicable: () => true,
};

const COLOR_THEME: Record<ColorMode, string> = { probability: "p-true-nucleotide", rainbow: "sequence-id", nucleotide: "residue-name" };
const REPR_TYPE: Record<ReprStyle, string> = { cartoon: "cartoon", "ball-and-stick": "ball-and-stick", surface: "gaussian-surface" };

interface Props {
  pdbUrl: string | null;
  style: ReprStyle;
  colorMode: ColorMode;
  highlight?: number[];        // 1-based residue numbers to mark
  onHoverResidue?: (r: number | null) => void;
  small?: boolean;
  toolbar?: React.ReactNode;
  resetSignal?: number;
}

export function MolViewer({ pdbUrl, style, colorMode, highlight, onHoverResidue, small, toolbar, resetSignal }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const plugin = useRef<PluginContext | null>(null);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const hoverCb = useRef(onHoverResidue);
  hoverCb.current = onHoverResidue;

  // create the plugin once
  useEffect(() => {
    let disposed = false;
    let ro: ResizeObserver | null = null;
    const p = new PluginContext(DefaultPluginSpec());
    (async () => {
      try {
        const probe = document.createElement("canvas");
        if (!probe.getContext("webgl2") && !probe.getContext("webgl")) throw new Error("WebGL is not available");
        await p.init();
        const ok = await p.mountAsync(host.current!);
        if (!ok) throw new Error("WebGL could not be initialised");
        if (disposed) { p.dispose(); return; }
        p.representation.structure.themes.colorThemeRegistry.add(ProbabilityTheme);
        p.canvas3d?.setProps({ renderer: { backgroundColor: Color(0x0b0a10) }, camera: { helper: { axes: { name: "off", params: {} } } } } as any);
        p.behaviors.interaction.hover.subscribe(({ current }) => {
          const loci = current.loci;
          if (StructureElement.Loci.is(loci)) {
            const loc = StructureElement.Loci.getFirstLocation(loci);
            hoverCb.current?.(loc ? StructureProperties.residue.auth_seq_id(loc) : null);
          } else hoverCb.current?.(null);
        });
        plugin.current = p;
        // keep the WebGL viewport in sync with the container size
        ro = new ResizeObserver(() => { p.handleResize(); p.canvas3d?.handleResize(); });
        ro.observe(host.current!);
        setReady(true);
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
        p.dispose();
      }
    })();
    return () => { disposed = true; ro?.disconnect(); plugin.current?.dispose(); plugin.current = null; };
  }, []);

  // (re)load the structure when the model, style or colouring changes
  useEffect(() => {
    const p = plugin.current;
    if (!ready || !p || !pdbUrl) return;
    let cancelled = false;
    (async () => {
      setLoading(true);
      try {
        const res = await fetch(pdbUrl);
        if (!res.ok) throw new Error(`Could not load the model (${res.status})`);
        const text = await res.text();
        if (cancelled) return;
        await p.clear();
        const data = await p.builders.data.rawData({ data: text, label: "model" });
        const traj = await p.builders.structure.parseTrajectory(data, "pdb");
        const model = await p.builders.structure.createModel(traj);
        const structure = await p.builders.structure.createStructure(model);
        const comp = await p.builders.structure.tryCreateComponentStatic(structure, "all");
        if (comp) {
          await p.builders.structure.representation.addRepresentation(comp, {
            type: REPR_TYPE[style] as any,
            color: COLOR_THEME[colorMode] as any,
            ...(style === "ball-and-stick" ? { typeParams: { sizeFactor: 0.35 } } : {}),
            ...(style === "surface" ? { typeParams: { alpha: 0.95 } } : {}),
          });
        }
        // the scene's bounding sphere is only known after the next commit, so reset the camera then
        p.handleResize();
        p.canvas3d?.handleResize();
        await new Promise((r) => setTimeout(r, 60));
        if (!cancelled) p.managers.camera.reset(undefined, 0);
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, [ready, pdbUrl, style, colorMode]);

  // mark residues linked from the 2D view / candidate panel
  useEffect(() => {
    const p = plugin.current;
    if (!ready || !p) return;
    const s: Structure | undefined = p.managers.structure.hierarchy.current.structures[0]?.cell.obj?.data;
    if (!s) return;
    p.managers.interactivity.lociSelects.deselectAll();
    if (highlight && highlight.length) {
      const sel = Script.getStructureSelection((Q) => Q.struct.generator.atomGroups({
        "residue-test": Q.core.set.has([Q.set(...highlight), Q.ammp("auth_seq_id")]),
      }), s);
      const loci = StructureSelection.toLociWithSourceUnits(sel);
      p.managers.interactivity.lociSelects.selectOnly({ loci });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, highlight?.join(","), loading]);

  useEffect(() => { if (resetSignal) plugin.current?.managers.camera.reset(); }, [resetSignal]);

  return (
    <div className={`viewer-wrap${small ? " sm" : ""}`}>
      <div ref={host} className="viewer-canvas" />
      {toolbar && !error && <div className="viewer-toolbar">{toolbar}</div>}
      {colorMode === "probability" && !error && (
        <div className="legend-bar">
          p(true nucleotide)
          <div className="scale" style={{ background: PROB_GRADIENT }} />
          <div className="row" style={{ justifyContent: "space-between" }}><span>low</span><span>high</span></div>
        </div>
      )}
      {error && (
        <div className="viewer-overlay">
          <div>
            <Icon name="alert" size={30} />
            <h2 style={{ margin: "10px 0 6px" }}>The 3D viewer could not start</h2>
            <p className="muted" style={{ maxWidth: 380 }}>{error}. Your browser or graphics driver may not support WebGL. You can still download the PDB file and open it in PyMOL, ChimeraX or Mol* desktop.</p>
            {pdbUrl && <a className="btn primary" href={`${pdbUrl}?download=1`}><Icon name="download" size={16} /> Download PDB</a>}
          </div>
        </div>
      )}
      {!error && (loading || !ready) && <div className="viewer-overlay" style={{ background: "transparent", pointerEvents: "none" }}><div className="spinner" /></div>}
    </div>
  );
}
