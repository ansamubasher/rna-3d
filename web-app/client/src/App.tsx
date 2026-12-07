import { useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes, useNavigate, useParams } from "react-router-dom";
import { Layout, Topbar } from "./components/Layout";
import { Alert, Loading } from "./components/common";
import { api } from "./api";
import { SubmitPage } from "./pages/SubmitPage";
import { StatusPage } from "./pages/StatusPage";
import { StructurePage } from "./pages/StructurePage";
import { SecondaryPage } from "./pages/SecondaryPage";
import { ChatPage } from "./pages/ChatPage";
import { HistoryPage } from "./pages/HistoryPage";
import { AboutPage } from "./pages/AboutPage";

/** Remount a page when the job id changes so its state starts fresh. */
function Keyed({ C }: { C: React.ComponentType }) {
  const { id } = useParams();
  return <C key={id} />;
}

function ShareRedirect() {
  const { token = "" } = useParams();
  const nav = useNavigate();
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.share(token)
      .then(async ({ jobId }) => {
        const j = await api.job(jobId);
        nav(`/jobs/${jobId}/${j.status === "finished" ? "3d" : "status"}`, { replace: true });
      })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, [token, nav]);
  if (error) return (<><Topbar crumbs={["Shared link"]} /><div className="page"><Alert kind="error">{error}</Alert></div></>);
  return <Loading label="Opening shared job…" />;
}

function NotFound() {
  return (<><Topbar crumbs={["Not found"]} /><div className="page"><Alert kind="warn">This page does not exist.</Alert></div></>);
}

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<SubmitPage />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/about" element={<AboutPage />} />
          <Route path="/share/:token" element={<ShareRedirect />} />
          <Route path="/jobs/:id" element={<JobIndex />} />
          <Route path="/jobs/:id/status" element={<Keyed C={StatusPage} />} />
          <Route path="/jobs/:id/3d" element={<Keyed C={StructurePage} />} />
          <Route path="/jobs/:id/2d" element={<Keyed C={SecondaryPage} />} />
          <Route path="/jobs/:id/chat" element={<Keyed C={ChatPage} />} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}

function JobIndex() {
  const { id } = useParams();
  return <Navigate to={`/jobs/${id}/status`} replace />;
}
