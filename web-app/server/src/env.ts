// Loaded first (index.ts imports it before anything else), so .env values are set before other modules read them.
import path from "node:path";
try { process.loadEnvFile(path.resolve(process.cwd(), ".env")); } catch { /* no .env */ }
