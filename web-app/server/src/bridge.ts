/**
 * Bridge to the project's real Python code (server/py/bridge.py), run with the validation engine's Python.
 *
 *   FOLDSCOPE_VE      validation_engine folder (default: the nearest grenade/validation_engine above server/)
 *   FOLDSCOPE_PYTHON  Python with gRNAde, ViennaRNA, biotite (default: <VE>/tools/venvs/rna/Scripts/python.exe)
 *   FOLDSCOPE_MODE    "demo" forces the built-in stand-ins even when the real code is available
 *
 * When the bridge is missing or a command fails, the pipeline falls back to the demo stand-ins and says so.
 */
import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const SERVER = process.cwd();
/** FOLDSCOPE_VE, else the first grenade/validation_engine found in this folder or any folder above it. */
function findVe(): string {
  if (process.env.FOLDSCOPE_VE) return path.resolve(process.env.FOLDSCOPE_VE);
  for (let dir = SERVER; ; dir = path.dirname(dir)) {
    const ve = path.join(dir, "grenade", "validation_engine");
    if (fs.existsSync(path.join(ve, "validate.py"))) return ve;
    if (path.dirname(dir) === dir) return path.join(SERVER, "..", "..", "grenade", "validation_engine");
  }
}
export const VE_DIR = findVe();
process.env.FOLDSCOPE_VE = VE_DIR;                       // bridge.py reads the same folder
const PYTHON = path.resolve(process.env.FOLDSCOPE_PYTHON ?? path.join(VE_DIR, "tools", "venvs", "rna",
  process.platform === "win32" ? "Scripts/python.exe" : "bin/python"));
const SCRIPT = path.join(SERVER, "py", "bridge.py");

let available: boolean | null = null;
export function bridgeAvailable(): boolean {
  if (available === null) {
    available = process.env.FOLDSCOPE_MODE !== "demo"
      && [PYTHON, SCRIPT, path.join(VE_DIR, "validate.py")].every((p) => fs.existsSync(p));
    console.log(available ? `Real pipeline: ${PYTHON} + ${VE_DIR}` : "Real pipeline not found: demo stand-ins only");
  }
  return available;
}

export class BridgeError extends Error {}

/** Run one bridge command; resolves with its JSON result. */
export function py<T>(cmd: "fold" | "templates" | "rnapro" | "validate", args: Record<string, string>, timeoutMs = 600_000): Promise<T> {
  const argv = [SCRIPT, cmd, ...Object.entries(args).flatMap(([k, v]) => [`--${k}`, v])];
  return new Promise((resolve, reject) => {
    execFile(PYTHON, argv, { timeout: timeoutMs, maxBuffer: 64 * 1024 * 1024, windowsHide: true, env: { ...process.env, PYTHONIOENCODING: "utf-8" } },
      (err, stdout, stderr) => {
        const last = stdout.trim().split(/\r?\n/).pop() ?? "";
        let out: any = null;
        try { out = JSON.parse(last); } catch { /* not JSON */ }
        if (out && !out.error) return resolve(out as T);
        const why = out?.error ?? (err?.killed ? `timed out after ${timeoutMs / 1000} s` : (stderr.trim().split(/\r?\n/).pop() || err?.message || "no output"));
        reject(new BridgeError(`${cmd}: ${why}`));
      });
  });
}
