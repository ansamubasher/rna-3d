import { Link } from "react-router-dom";
import { Topbar } from "../components/Layout";
import { Alert } from "../components/common";
import { Icon } from "../components/Icon";

const FLOW = [
  ["Sequence", "Validated input, optional dot-bracket"],
  ["Template search", "Ten methods, incl. a two-tower retriever and structural-token search"],
  ["Learned selector", "LambdaRank ranks ~50 pooled candidates, keeps the top 5"],
  ["RNAPro", "Released checkpoint, unchanged: 5 predicted structures"],
  ["Validation engine", "gRNAde perplexity ranks the 5 and labels confidence"],
  ["Results", "3D viewer, 2D diagram, templates and chat"],
];

export function AboutPage() {
  return (
    <>
      <Topbar crumbs={["Learn", "How predictions work"]} />
      <div className="page">
        <div className="page-head"><div><h1>How predictions work</h1><p>What the results are based on, and where they can be weak.</p></div></div>

        <div className="card" style={{ marginBottom: 16 }}>
          <h3>Pipeline</h3>
          <div className="flow" style={{ marginTop: 12 }}>
            {FLOW.map(([t, d], i) => (
              <div key={t} className="node"><b>{i + 1}. {t}</b><span className="muted">{d}</span></div>
            ))}
          </div>
        </div>

        <div className="about-grid">
          <div className="card">
            <h2 style={{ marginBottom: 10 }}>What predictions are based on</h2>
            <ul>
              <li><b>Structural templates.</b> RNAPro's accuracy follows the best template it is given. Templates are searched in a library of solved PDB chains, only using structures released before the target (date filter).</li>
              <li><b>A learned template selector.</b> On the 176 test chains it picks templates closer to the true structure than the first-place Kaggle search: +0.043 TM-score at top 1 and +0.026 at top 5, with every interval above zero.</li>
              <li><b>RNAPro.</b> The released <span className="mono">RNAPro-Private-Best-500M</span> checkpoint, run unchanged with the top 5 templates, a multiple sequence alignment and RibonanzaNet2 features. It predicts one C1′ atom per nucleotide.</li>
              <li><b>A validation engine.</b> gRNAde scores how well the sequence fits each predicted backbone (teacher-forced perplexity). On 13 CASP15 targets its top pick had a mean TM-score of 0.464, against 0.279 for a random pick and 0.552 for the best structure available.</li>
            </ul>
          </div>
          <div className="card">
            <h2 style={{ marginBottom: 10 }}>Where they can be weak</h2>
            <ul>
              <li><b>No close template.</b> Accuracy is bounded by the best template in the library; only about 58% of validation queries have a structurally similar one.</li>
              <li><b>Better templates don't always give better structures.</b> RNAPro's final predictions stayed at a similar level with either template set (best-of-5 TM 0.758 vs 0.764 on test). It gains clearly only from near-perfect templates.</li>
              <li><b>Rough confidence labels.</b> The engine's original thresholds were fitted on 13 CASP15 targets. On the short test RNAs they labelled almost everything low, so the site re-fits them on the 141 test RNAs (top model's gRNAde perplexity against its TM-score; TM ≥ 0.45 counts as high, ≥ 0.30 as medium). Each RNA is labelled with thresholds fitted on the other 140. In those leave-one-out tests the labels reach 49% balanced accuracy (chance is 33%). "High" is right 91% of the time but is given sparingly; "medium" is a wide, uncertain band. Treat the label as a coarse guide.</li>
              <li><b>Long RNAs and pseudoknots.</b> Sequences are limited to 500 nt (the gRNAde checkpoint's training limit). Predicted secondary structures do not include pseudoknots.</li>
              <li><b>Research aid only.</b> Results are retrospective; a prospective blind test is still needed. Do not use them for clinical decisions.</li>
            </ul>
          </div>
        </div>

        <div style={{ marginTop: 16 }}>
          <Alert kind="info">
            <b>Only real results.</b> RNAPro needs a data-centre GPU, so it does not run live. The app therefore accepts only the project's
            141 test RNAs, for which the group's real RNAPro structures exist (precomputed on Kaggle GPUs, with the selector's templates and,
            as the baseline, john's templates). Each job uses ViennaRNA RNAfold for the secondary structure, the templates the group's pipeline
            chose, and the gRNAde validation engine (the released checkpoint, run on CPU) to rank the five models and set the confidence label.
            Each model's TM-score against the experimental structure is shown for reference and is never used for ranking.
            Any other sequence is refused, and if the project's Python code is missing no job runs: nothing is ever made up.
          </Alert>
        </div>

        <div className="cta" style={{ marginTop: 16 }}>
          <div><h2>Ready to try your own prediction?</h2><div className="muted">Paste a sequence or upload a FASTA file.</div></div>
          <Link to="/" className="btn primary lg">Start your prediction <Icon name="arrow" size={17} /></Link>
        </div>
      </div>
    </>
  );
}
