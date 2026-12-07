import { useEffect, useState } from "react";
import { api, type Job, type Results } from "../api";

/** Loads a job and, once it has finished, its results. Polls while the job is still running. */
export function useResults(id: string) {
  const [job, setJob] = useState<Job | null>(null);
  const [results, setResults] = useState<Results | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let stop = false; let t: number | undefined;
    setJob(null); setResults(null); setError(null);
    const tick = async () => {
      try {
        const j = await api.job(id);
        if (stop) return;
        setJob(j);
        if (j.status === "finished") { const r = await api.results(id); if (!stop) setResults(r); return; }
        if (j.status !== "failed") t = window.setTimeout(tick, 2000);
      } catch (e) { if (!stop) setError(e instanceof Error ? e.message : String(e)); }
    };
    void tick();
    return () => { stop = true; window.clearTimeout(t); };
  }, [id]);
  return { job, results, error };
}
