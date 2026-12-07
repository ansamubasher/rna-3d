import { NavLink, Outlet, useLocation, useMatch } from "react-router-dom";
import { useEffect, useState } from "react";
import { Icon } from "./Icon";
import { api, lastJob } from "../api";

export function Layout() {
  const match = useMatch("/jobs/:id/*");
  const routeJob = match?.params.id;
  const [last, setLast] = useState<string | null>(lastJob.get());
  const loc = useLocation();
  useEffect(() => {
    if (routeJob) { lastJob.set(routeJob); setLast(routeJob); }
  }, [routeJob]);
  useEffect(() => { window.scrollTo(0, 0); }, [loc.pathname]);
  const [mode, setMode] = useState<"demo" | "hybrid" | null>(null);
  useEffect(() => { api.config().then((c) => setMode(c.mode)).catch(() => setMode(null)); }, []);
  const job = routeJob ?? last;

  const jobLink = (to: string, icon: string, label: string) => (
    <NavLink to={job ? `/jobs/${job}/${to}` : "#"} className={({ isActive }) => `nav-item${isActive && job ? " active" : ""}${job ? "" : " disabled"}`} title={job ? `${label} for ${job}` : "Submit a sequence first"}>
      <Icon name={icon} /> <span>{label}</span>
    </NavLink>
  );

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><img src="/favicon.svg" width={26} height={26} alt="" /></div>
          <div>
            <div className="brand-name">FoldScope</div>
            <div className="brand-sub">3D RNA folding · F26-214</div>
          </div>
        </div>
        <div className="nav-label">Workspace</div>
        <NavLink to="/" end className={({ isActive }) => `nav-item${isActive ? " active" : ""}`}><Icon name="plus" /> <span>New prediction</span></NavLink>
        <NavLink to="/history" className={({ isActive }) => `nav-item${isActive ? " active" : ""}`}><Icon name="queue" /> <span>Job queue &amp; history</span></NavLink>
        <div className="nav-label">{job ? `Job ${job}` : "Current job"}</div>
        {jobLink("status", "clock", "Status")}
        {jobLink("3d", "cube", "3D structure")}
        {jobLink("2d", "graph", "2D structure")}
        {jobLink("chat", "chat", "Chat with structure")}
        <div className="nav-label">Learn</div>
        <NavLink to="/about" className={({ isActive }) => `nav-item${isActive ? " active" : ""}`}><Icon name="info" /> <span>How predictions work</span></NavLink>
        <div className="sidebar-foot">
          {mode === "hybrid"
            ? <><strong>Real pipeline.</strong> ViennaRNA, john search and the gRNAde validation engine run live. 3D models are real RNAPro outputs for the 141 test RNAs and a demo builder otherwise. See <NavLink to="/about">how it works</NavLink>.</>
            : <><strong>Demo mode.</strong> Models come from a coarse built-in builder, not RNAPro. See <NavLink to="/about">how it works</NavLink>.</>}
        </div>
      </aside>
      <div className="main">
        <Outlet />
      </div>
    </div>
  );
}

export function Topbar({ crumbs, right }: { crumbs: (string | React.ReactNode)[]; right?: React.ReactNode }) {
  return (
    <div className="topbar">
      <div className="crumbs">
        {crumbs.map((c, i) => (
          <span key={i} className="row" style={{ gap: 8 }}>
            {i > 0 && <span className="faint">/</span>}
            {i === crumbs.length - 1 ? <strong>{c}</strong> : c}
          </span>
        ))}
      </div>
      <div className="row">{right}</div>
    </div>
  );
}
