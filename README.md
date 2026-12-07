# FoldScope — FYP F26-214 web application (demo mode)

The web application from the report (Chapter 4.8 screens, FR-1 to FR-19), built with **React + TypeScript + Vite + Mol\*** on the front end and **Node.js + Express** with SQLite on the back end.

It runs in **hybrid mode** when the project's Python code (`grenade/validation_engine`) sits next to this folder: every job runs the real ViennaRNA, john template search and gRNAde validation engine, and the project's 141 test RNAs get the group's real RNAPro structures. RNAPro needs a data-centre GPU, so for any other sequence the 3D models come from a demo builder, and the pages say so. Without the Python code, the app falls back to **demo mode**, with stand-ins for every stage. Every screen, state and error path works for any sequence.

## Run it

Needs Node.js 22.13 or later (it uses the built-in `node:sqlite`).

```powershell
npm run install:all
npm run dev
```

- Web app: http://localhost:5180
- API: http://localhost:8787 (Vite proxies `/api`)

For a production build, run `npm run build` and then `npm start`. The API then serves the built client at http://localhost:8787.

**Optional chat model.** Copy `server/.env.example` to `server/.env` and set `ANTHROPIC_API_KEY`. "Chat with structure" then uses Claude (`claude-opus-5-5`). Without a key, the chat gives offline answers built from the same metadata, and the UI says so.

## What is real and what is a stand-in

| Pipeline stage | Hybrid mode (real code available) | Demo fallback |
|---|---|---|
| Input validation | Real (client and server share the same rules) | same |
| Secondary structure | **ViennaRNA RNAfold** (MFE) | Zuker-style folder (`server/src/fold.ts`) |
| Template search | **Test RNAs:** the templates the group's pipeline used (`chosen_templates*.csv`). **Other sequences:** john's search (the first-place method) run live over the 1,549 training chains, shown as the baseline | 3-mer similarity + sequence identity |
| Template selection | **Test RNAs:** the group's LambdaRank selector's five. **Other sequences:** demo weighted score (the selector needs all ten methods' features, too heavy for a live request) | demo weighted score |
| Structure prediction | **Test RNAs (141):** the group's real RNAPro outputs (Private-Best-500M, precomputed on Kaggle T4 GPUs), selector templates, with john-template runs as the baseline. **Other sequences:** demo builder | coarse 3D builder (`server/src/model3d.ts`) |
| Validation and ranking | **gRNAde validation engine** (released checkpoint, CPU): perplexity, within-target z-score, p(true nt) per residue as the B-factor | demo scorer |
| Confidence label | `confidence_thresholds.json` (fitted on CASP15); lowered one level for demo-builder models or when no close template is found | demo thresholds |
| TM-score | Test RNAs only: each model's TM-score against the experimental structure (from the evaluation run; never used for ranking) | — |

**How it connects.** `server/src/bridge.ts` runs `server/py/bridge.py` with the validation engine's Python (`fold`, `templates`, `rnapro`, `validate` commands, one JSON line each). Each stage falls back to the demo stand-in if a command fails, and adds a warning. Data the bridge reads, all from `grenade/validation_engine/kaggle/outputs/`: `alizeh-rnapro-run-{selector,john}-test/` (RNAPro structures), `alizeh-rnapro-inputs-test/` (template lists), `ve-rnapro-inputs/subset_all.csv` (test RNA sequences), `local-{selector,john}/eval/per_candidate.csv` (TM-scores).

Settings (optional, in `server/.env`): `FOLDSCOPE_VE` (path to `validation_engine`), `FOLDSCOPE_PYTHON` (Python with gRNAde, ViennaRNA, biotite, scikit-learn), `FOLDSCOPE_MODE=demo` (force demo mode). Try the example **"Test-set RNA 4QEI_C (real RNAPro)"** on the submit page to see the fully real path. A job takes about 30 s, most of it loading gRNAde.

## Requirements covered

| Requirement | Where |
|---|---|
| FR-1 to FR-3: sequence input and validation, file upload, dot-bracket | `pages/SubmitPage.tsx`, `validation.ts`, `server/src/structure.ts` |
| FR-4: job status, 6 stages, leave and return, failure reason and resubmit | `pages/StatusPage.tsx`, `server/src/pipeline.ts` |
| FR-12, FR-13: Mol\* viewer, cartoon / ball-and-stick / surface, p(true nt) colouring, PDB download, WebGL error fallback | `components/MolViewer.tsx`, `pages/StructurePage.tsx` |
| FR-14 to FR-16: top-5 ranked candidates vs baseline, templates used, confidence with reason, warnings | `pages/StructurePage.tsx` |
| FR-17: 2D diagram (zoom, pan, drag), element legend and details, dot-bracket with its source, linked 3D | `components/Rna2D.tsx`, `pages/SecondaryPage.tsx` |
| FR-5, FR-6: run history, search, reopen, re-run, share link | `pages/HistoryPage.tsx`, `/share/:token` |
| FR-18: chat with suggested questions, saved history, clear with confirmation, retry | `pages/ChatPage.tsx`, `server/src/chat.ts` |
| FR-19: prediction information page | `pages/AboutPage.tsx` |

## Differences from the report's stack

- **Back end.** Express and SQLite instead of FastAPI and PostgreSQL. The tables follow the web-app half of the ER diagram (Fig 4.16).
- **Job queue.** An in-process queue instead of Celery and Redis. Unfinished jobs are re-queued when the server restarts.
- **2D diagram.** A custom SVG renderer that uses RNAplot's layout, instead of fornac. fornac depends on d3 v3 and doesn't bundle with modern tooling.
- **Not implemented yet.** Binding-pocket detection is FYP-2 work. The chat says pockets are "not available".
