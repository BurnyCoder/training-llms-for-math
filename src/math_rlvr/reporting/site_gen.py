"""Global context: Static interactive Plotly explorer exported to site/ for GitHub Pages.

Local explanation: Copies generated publication figures into site/figures/, serializes all
evaluation summaries, bootstrap CIs, pairwise McNemar tests, training curves, and concrete
side-by-side model outputs into site/data.json, and renders an interactive colorful UI in
site/index.html featuring a Layman/Expert toggle, interactive Plotly charts, and output diffs.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any


def build_static_site(
    repo_root: Path,
    eval_summaries: list[dict[str, Any]],
    pairwise_stats: list[dict[str, Any]],
    metrics_by_run: dict[str, list[dict[str, Any]]],
    qualitative_examples: list[dict[str, Any]],
    format_bias_audit: list[dict[str, Any]] | None = None,
    run_status_matrix: list[dict[str, Any]] | None = None,
) -> Path:
    """Export site/data.json, site/figures/*, and interactive site/index.html for GitHub Pages."""
    site_dir = repo_root / "site"
    fig_dst = site_dir / "figures"
    fig_dst.mkdir(parents=True, exist_ok=True)

    fig_src = repo_root / "reports" / "figures"
    if fig_src.exists():
        for pat in ("*.png", "*.gif"):
            for img in fig_src.glob(pat):
                shutil.copy2(img, fig_dst / img.name)

    payload = {
        "eval_summaries": eval_summaries,
        "pairwise_stats": pairwise_stats,
        "metrics_by_run": metrics_by_run,
        "qualitative_examples": qualitative_examples,
        "format_bias_audit": format_bias_audit or [],
        "run_status_matrix": run_status_matrix or [],
    }
    (site_dir / "data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Training Small LLMs for Math — Interactive Scientific Explorer</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root { --bg:#080d1a; --card:#111930; --border:#25345c; --text:#eef4ff; --muted:#97abd4; --accent:#38bdf8; --ok:#34d399; --warn:#fbbf24; --bad:#f87171; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.6; }
    .hero { background:linear-gradient(135deg,#0f1b3d 0%,#132a4a 55%,#1b1642 100%); border-bottom:1px solid var(--border); padding:36px 24px; }
    .wrap { max-width:1260px; margin:0 auto; padding:24px; }
    .badge { display:inline-block; padding:4px 11px; border-radius:999px; font-size:12px; font-weight:700; background:rgba(56,189,248,0.16); color:var(--accent); margin-right:8px; margin-bottom:8px; }
    .toggle-btn { background:#1c294d; color:#fff; border:1px solid var(--accent); border-radius:999px; padding:8px 16px; cursor:pointer; font-weight:600; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(520px,1fr)); gap:18px; margin-bottom:20px; }
    .card { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:20px; margin-bottom:18px; }
    table { width:100%; border-collapse:collapse; font-size:13.5px; }
    th, td { border-bottom:1px solid var(--border); padding:9px 8px; text-align:left; }
    th { color:var(--accent); }
    img.fig { width:100%; border-radius:10px; border:1px solid var(--border); background:#fff; }
    pre { white-space:pre-wrap; background:#090f20; border:1px solid #1e2c52; border-radius:8px; padding:12px; font-size:12.5px; max-height:240px; overflow:auto; }
    .ok { color:var(--ok); font-weight:700; } .bad { color:var(--bad); font-weight:700; } .warn { color:var(--warn); font-weight:700; }
    .pill { display:inline-block; padding:2px 9px; border-radius:999px; font-size:11.5px; font-weight:700; }
    .pill-done { background:rgba(52,211,153,0.18); color:var(--ok); }
    .pill-run { background:rgba(251,191,36,0.20); color:var(--warn); }
    .pill-plan { background:rgba(151,171,212,0.14); color:var(--muted); }
    .callouts { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:16px; margin-bottom:20px; }
    .callout-pos { border-left:4px solid var(--ok); }
    .callout-neg { border-left:4px solid var(--bad); }
    .callout-audit { border-left:4px solid var(--warn); }
    a { color:var(--accent); }
  </style>
</head>
<body>
  <div class="hero">
    <div class="wrap" style="padding:0;">
      <span class="badge">Preregistered Multi-Paradigm Study</span>
      <span class="badge">Zero Hand-Typed Numbers</span>
      <span class="badge">RTX 5070 8GB Blackwell</span>
      <span class="badge" id="progressBadge">Loading status...</span>
      <h1 style="margin:8px 0;">Training Small LLMs for Mathematical Reasoning</h1>
      <p id="modeDesc" style="color:var(--muted);max-width:960px;"></p>
      <div style="margin-top:14px;display:flex;gap:14px;flex-wrap:wrap;align-items:center;">
        <button class="toggle-btn" id="modeToggle">Switch to Expert Mode</button>
        <a href="https://github.com/BurnyCoder/training-llms-for-math-reinforcement-learning-drgrpo-dapo-finetuning">GitHub Repo</a>
        <a href="https://huggingface.co/collections/BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167">Hugging Face Collection</a>
        <a href="https://github.com/BurnyCoder/training-llms-for-math-reinforcement-learning-drgrpo-dapo-finetuning/blob/main/reports/reviews/review-03-m1-results.md">Audit #3</a>
        <a href="https://github.com/BurnyCoder/training-llms-for-math-reinforcement-learning-drgrpo-dapo-finetuning/blob/main/reports/reviews/review-04-m2-results.md">Audit #4</a>
      </div>
    </div>
  </div>

  <div class="wrap">
    <div class="callouts" id="findingsCallouts">
      <div class="card callout-pos">
        <h3 style="margin-top:0;color:var(--ok);">Positive Empirical Signal (Format-Deconfounded)</h3>
        <p id="posFinding" style="margin:0;color:var(--text);font-size:14px;"></p>
      </div>
      <div class="card callout-audit">
        <h3 style="margin-top:0;color:var(--warn);">Red-Team Audits #3 &amp; #4: Format &amp; Truncation Guards</h3>
        <p id="auditFinding" style="margin:0;color:var(--text);font-size:14px;"></p>
      </div>
      <div class="card callout-neg">
        <h3 style="margin-top:0;color:var(--bad);">Negative &amp; Trade-Off Results (Openly Reported)</h3>
        <p id="negFinding" style="margin:0;color:var(--text);font-size:14px;"></p>
      </div>
    </div>

    <div class="grid">
      <div class="card"><div id="barChart" style="height:380px;"></div></div>
      <div class="card"><div id="passkChart" style="height:380px;"></div></div>
    </div>

    <div class="grid">
      <div class="card">
        <h2 style="margin-top:0;">Format-Extraction Bias Audit (Deconfounded vs. Strict <code>\boxed{}</code>)</h2>
        <div id="formatChart" style="height:340px;"></div>
      </div>
      <div class="card">
        <h2 style="margin-top:0;">Training Dynamics (Cumulative True Accuracy)</h2>
        <div id="dynChart" style="height:340px;"></div>
      </div>
    </div>

    <div class="card">
      <h2 style="margin-top:0;">Evaluation Matrix (Auto-Generated From Raw Results — Format-Deconfounded)</h2>
      <div style="overflow-x:auto;"><table id="resultsTable"></table></div>
    </div>

    <div class="card">
      <h2 style="margin-top:0;">Paired Statistical Significance (10,000 Bootstrap CIs + Exact McNemar)</h2>
      <div style="overflow-x:auto;"><table id="statsTable"></table></div>
    </div>

    <div class="card">
      <h2 style="margin-top:0;">Live 38-Run Experiment Status &amp; Diff Matrix (Completed / Running / Planned)</h2>
      <div style="overflow-x:auto;"><table id="statusTable"></table></div>
    </div>

    <div class="card">
      <h2 style="margin-top:0;">Side-by-Side Concrete Model Outputs vs. Ground Truth</h2>
      <div id="examplesBox"></div>
    </div>

    <div class="grid">
      <div class="card">
        <h3 style="margin-top:0;">Animated Training &amp; Eval Evolution (1,920 Matched Rollouts)</h3>
        <img class="fig" src="figures/rlvr_training_evolution.gif" alt="Animated RLVR training evolution" />
      </div>
      <div class="card">
        <h3 style="margin-top:0;">Positive vs. Negative Paired Deltas &amp; Format Bias</h3>
        <img class="fig" src="figures/positive_vs_negative_results.png" alt="Positive vs negative results" />
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <h3 style="margin-top:0;">4-Panel Training Dynamics (Reward, Loss &amp; Entropy, Accuracy, Length)</h3>
        <img class="fig" src="figures/training_dynamics.png" alt="Training dynamics" />
      </div>
      <div class="card">
        <h3 style="margin-top:0;">Concrete Model Outputs vs. Ground Truth (Win &amp; Failure)</h3>
        <img class="fig" src="figures/output_examples_comparison.png" alt="Concrete output examples" />
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <h3 style="margin-top:0;">System Architecture</h3>
        <img class="fig" src="figures/architecture_diagram.png" alt="Architecture diagram" />
      </div>
      <div class="card">
        <h3 style="margin-top:0;">One-Image Paper Summary</h3>
        <img class="fig" src="figures/twitter_summary.png" alt="Summary infographic" />
      </div>
    </div>
  </div>

  <script>
    const LAYMAN_DESC = "Can we teach a small AI model to genuinely reason through math rather than reciting memorized homework? This interactive dashboard compares real math-verified reinforcement learning (Dr. GRPO, DAPO), Python calculator tool use, teacher distillation, fake coin-flip reward controls, and a brand-new AI trained from scratch on freshly generated math.";
    const EXPERT_DESC = "Controlled 38-run preregistered study across Qwen2.5-Math-1.5B, Qwen3-1.7B, Llama-3.2-1B-Instruct, and a zero-contamination 35M scratch Transformer testing H1-H6: GRPO optimization bias, Shao et al. active-clipping spurious reward controls (random0.5, box_only_format), Yue et al. Pass@k capability boundaries, ToRL multi-turn env_mask=0 TIR, and 8-gram decontaminated OOD transfer.";
    const POS_LAYMAN = "At exact matched 1,920 training attempts on one 8 GB laptop GPU, M2 (DAPO) improved on 10/11 benchmarks with ZERO regressions and wrote shorter answers than M1 (Dr. GRPO) on all 11: GSM-Plus 65.3% → 74.7% (first individual Holm-significant win, p_Holm=0.014), GSM8K 76.7% → 84.0%, AMC23 27.5% → 40.0%, first greedy AIME25 solve (3.3%), AIME24 cutoff rate halved (43.3% → 23.3%), and MATH-500 8-vote majority jumped to 78.1% vs M1's 68.8%. M1 still leads on GSM-Symbolic main (74.0% vs 68.7%, p=0.0076).";
    const POS_EXPERT = "Under exact 1,920-rollout parity (Audit #3/#4 format-deconfounded & truncation-guarded), M2 (DAPO: token-level loss, soft overlong shaping, truncated masking, Clip-Higher 0.28) improves on 10/11 benchmarks with 0 regressions: GSM-Plus 74.7% (+9.33 pp, p=0.0013, p_Holm=0.0144), GSM8K 84.0% (+7.33 pp, p=0.0127), AMC23 40.0% (+12.5 pp), first greedy AIME25 solve (3.3%), shorter completions on 11/11 (60k fewer train tokens), AIME24 truncation halved (43.3% → 23.3%), and MATH-500 Maj@8 78.1% vs M1 68.8% (Pass@16 90.6% vs 87.5%). M1 leads GSM-Symbolic main (74.0%, p=0.0076); pooled M2 vs M1 greedy delta (+0.85 pp, p=0.367) is non-significant.";
    const AUDIT_LAYMAN = "Two self-audits caught hidden grading traps: (1) Audit #3 caught that checking only \\boxed{} made M1 look +33.3% better on counterfactual problems even though Base already got 92.7% in plain sentences; (2) Audit #4 caught 3 greedy and 30 Pass@16 cut-off answers (including infinite loops) getting lucky fallback matches, so truncated answers now strictly require \\boxed{} across all runs.";
    const AUDIT_EXPERT = "Audit #3 eliminated a +5 to +38 pp format-extraction confounder (calibrating Base GSM8K to 76.7% vs Qwen's 76.8%). Audit #4 caught truncated-unboxed grader leakage (3 greedy amc23 rows, 30 Pass@16 samples) and enforced require_box=hit_max symmetrically across Base, M1, and M2 (correcting amc23 to an exact 40.0% M1/M2 tie). Audit #4 also verified nearly identical final-40-step entropy (M2 0.225 vs M1 0.231) and showed batch-level filter_groups fired only 1/120 batches due to soft overlong variance.";
    const NEG_LAYMAN = "We report setbacks openly: (1) Both M1 (87.5%) and M2 (90.6%) still sit below Base's 93.8% 16-try ceiling on MATH-500; (2) both M1 and M2 dropped identically -13.6% on unseen polynomial multiplication (22.7% → 9.1%), while M2 trailed M1 by -5.3% on GSM-Symbolic main; (3) AIME25 still truncates 46.7% with fake Python outputs; and (4) H1 stays unproven until our fake coin-flip control (C1) runs next session.";
    const NEG_EXPERT = "Open negative/trade-off results: (1) Both zero-KL policies remain below Base's 93.8% MATH-500 Pass@16 ceiling (M1 87.5%, M2 90.6%, replicating Yue et al.); (2) both M1 and M2 regressed identically -13.6 pp on unseen polynomial_multiplication (22.7% → 9.1%), M2 lagged M1 by -5.33 pp on gsm_symbolic_main and -3.1 pp on procmath_ood Maj@8, and M1 dropped -4.67 pp on procmath_counterfactual; (3) AIME25 still truncates 46.7% with hallucinated ```output blocks (motivating Track 3 TIR); (4) H1 stays strictly hedged pending Stage D C1/C2 controls.";
    let expertMode = false;
    function syncMode() {
      document.getElementById('modeDesc').textContent = expertMode ? EXPERT_DESC : LAYMAN_DESC;
      document.getElementById('posFinding').textContent = expertMode ? POS_EXPERT : POS_LAYMAN;
      document.getElementById('auditFinding').textContent = expertMode ? AUDIT_EXPERT : AUDIT_LAYMAN;
      document.getElementById('negFinding').textContent = expertMode ? NEG_EXPERT : NEG_LAYMAN;
      document.getElementById('modeToggle').textContent = expertMode ? "Switch to Layman Mode" : "Switch to Expert Mode";
    }
    document.getElementById('modeToggle').onclick = () => { expertMode = !expertMode; syncMode(); };
    syncMode();

    const palette = ['#38bdf8','#34d399','#fbbf24','#f87171','#c084fc','#60a5fa','#fb923c'];
    const baseLayout = (title, ylab) => ({
      title, paper_bgcolor:'#111930', plot_bgcolor:'#090f20',
      font:{color:'#eef4ff'}, margin:{t:46,r:18,b:52,l:56},
      xaxis:{gridcolor:'#1c284a'}, yaxis:{title:ylab, gridcolor:'#1c284a', range:[0,105]}
    });

    fetch('data.json').then(r => r.json()).then(data => {
      const runs = data.eval_summaries || [];
      const benches = ['procmath_ood','gsm_symbolic_main','gsm8k','math500'];
      const bLabels = ['ProcMath-OOD (Clean)','GSM-Symbolic','GSM8K','MATH-500'];

      if (runs.length) {
        Plotly.newPlot('barChart', runs.slice(0, 8).map((r, i) => ({
          type:'bar', name:r.run_id, x:bLabels,
          y:benches.map(b => r.benchmarks?.[b] ? +(r.benchmarks[b].pass_at_1_greedy * 100).toFixed(1) : 0),
          marker:{color:palette[i % palette.length]}
        })), {...baseLayout('Greedy Pass@1 Accuracy (%) Across Clean & Standard Tiers', 'Accuracy (%)'), barmode:'group'});

        const pkTraces = [];
        runs.forEach((r, i) => {
          const s = r.benchmarks?.math500?.sampled || r.benchmarks?.procmath_ood?.sampled;
          if (!s) return;
          const ks = [1,4,8,16].filter(k => s[`pass_at_${k}`] != null);
          if (ks.length) pkTraces.push({
            x:ks, y:ks.map(k => +(s[`pass_at_${k}`] * 100).toFixed(1)),
            mode:'lines+markers', name:r.run_id, line:{width:3, color:palette[i % palette.length]}
          });
        });
        Plotly.newPlot('passkChart', pkTraces.length ? pkTraces : [{x:[1,16], y:[0,0], name:'Pending'}],
          baseLayout('Pass@k Capability-Boundary Curves (T=0.6, top_p=0.95)', 'Unbiased Pass@k (%)'));
      } else {
        Plotly.newPlot('barChart', [], baseLayout('Greedy Pass@1 — Awaiting Runs 01–37', 'Accuracy (%)'));
        Plotly.newPlot('passkChart', [], baseLayout('Pass@k Curves — Awaiting Runs 01–37', 'Pass@k (%)'));
      }

      const mByRun = data.metrics_by_run || {};
      const trainEntries = Object.entries(mByRun).filter(([rid]) => rid !== 'SMOKE-00' && !rid.startsWith('EVAL-'));
      const dynTraces = trainEntries.slice(0, 8).map(([rid, rows], i) => ({
        x:rows.map(x => x.step),
        y:rows.map(x => x.cum_true_acc != null ? +(x.cum_true_acc * 100).toFixed(2) : null),
        mode:'lines', name:rid, line:{width:2.5, color:palette[i % palette.length]}
      }));
      Plotly.newPlot('dynChart', dynTraces.length ? dynTraces : [{x:[0], y:[0], name:'Pending'}],
        baseLayout('Cumulative True Symbolic Accuracy During Training (%)', 'True Accuracy (%)'));

      const fmtAudit = data.format_bias_audit || [];
      if (fmtAudit.length) {
        const refRun = runs[0]?.run_id;
        const baseAudit = fmtAudit.filter(x => x.run_id === refRun);
        Plotly.newPlot('formatChart', [
          { type:'bar', name:`${refRun} (Deconfounded)`, x:baseAudit.map(x => x.benchmark), y:baseAudit.map(x => x.deconfounded_pct), marker:{color:'#38bdf8'} },
          { type:'bar', name:`${refRun} (Strict \\boxed{})`, x:baseAudit.map(x => x.benchmark), y:baseAudit.map(x => x.strict_box_pct), marker:{color:'#fbbf24'} }
        ], {...baseLayout('Base Model Format-Extraction Gap (%): Deconfounded vs. Strict \\boxed{}', 'Accuracy (%)'), barmode:'group'});
      }

      const statusRows = data.run_status_matrix || [];
      const nDone = statusRows.filter(r => r.status === 'DONE').length;
      const active = statusRows.filter(r => r.status === 'RUNNING' || r.status === 'EVALUATING');
      document.getElementById('progressBadge').textContent =
        `${nDone} / ${statusRows.length || 38} Done` + (active.length ? ` · Active: ${active[0].run_id} (${active[0].progress_detail})` : '');
      const pillFor = s => s === 'DONE' ? 'pill-done' : (s === 'RUNNING' || s === 'EVALUATING' ? 'pill-run' : 'pill-plan');
      document.getElementById('statusTable').innerHTML =
        '<tr><th>#</th><th>Run ID</th><th>Stage</th><th>Status</th><th>Model</th><th>Method / Reward</th><th>Exact Difference vs. Reference</th></tr>' +
        statusRows.map(r => `<tr><td>${String(r.run_number).padStart(2,'0')}</td><td><code>${r.run_id}</code></td><td>${r.stage}</td>` +
          `<td><span class="pill ${pillFor(r.status)}">${r.status}</span> <span style="color:var(--muted);font-size:12px;">${(r.status==='RUNNING'||r.status==='EVALUATING')?r.progress_detail:''}</span></td>` +
          `<td><code>${r.model_id}</code></td><td><code>${r.loss_type}</code> / <code>${r.reward_mode}</code></td><td>${r.diff_from_reference}</td></tr>`).join('');

      const fmt = v => v != null ? (v * 100).toFixed(1) + '%' : '—';
      document.getElementById('resultsTable').innerHTML =
        '<tr><th>Run ID</th><th>Stage</th><th>Category</th><th>ProcMath-OOD</th><th>GSM-Sym</th><th>GSM8K</th><th>MATH-500</th><th>MATH Pass@16</th></tr>' +
        (runs.length ? runs.map(r => `<tr><td><code>${r.run_id}</code></td><td>${r.stage}</td><td>${r.category}</td>` +
          `<td>${fmt(r.benchmarks?.procmath_ood?.pass_at_1_greedy)}</td>` +
          `<td>${fmt(r.benchmarks?.gsm_symbolic_main?.pass_at_1_greedy)}</td>` +
          `<td>${fmt(r.benchmarks?.gsm8k?.pass_at_1_greedy)}</td>` +
          `<td>${fmt(r.benchmarks?.math500?.pass_at_1_greedy)}</td>` +
          `<td>${fmt(r.benchmarks?.math500?.sampled?.pass_at_16)}</td></tr>`).join('')
        : '<tr><td colspan="8" style="color:var(--muted);">No completed evaluation summaries yet.</td></tr>');

      const stats = data.pairwise_stats || [];
      document.getElementById('statsTable').innerHTML =
        '<tr><th>Comparison</th><th>Benchmark</th><th>Delta pp [95% CI]</th><th>McNemar p</th><th>Holm p</th><th>Cohen h</th></tr>' +
        (stats.length ? stats.map(p => `<tr><td><code>${p.run_a}</code> vs <code>${p.run_b}</code></td><td>${p.benchmark}</td>` +
          `<td>${p.delta_pp >= 0 ? '+' : ''}${p.delta_pp.toFixed(2)} [${p.ci_low_pp.toFixed(2)}, ${p.ci_high_pp.toFixed(2)}]</td>` +
          `<td>${p.mcnemar_p.toExponential(2)}</td><td>${(p.holm_p ?? p.mcnemar_p).toExponential(2)}</td><td>${p.cohens_h.toFixed(3)}</td></tr>`).join('')
        : '<tr><td colspan="6" style="color:var(--muted);">Pairwise significance tests populate once ≥ 2 runs complete.</td></tr>');

      const exs = data.qualitative_examples || [];
      document.getElementById('examplesBox').innerHTML = exs.length ? exs.map(ex => `
        <div style="border-top:1px solid var(--border);padding:14px 0;">
          <div><strong>[${ex.benchmark}] ${ex.id}</strong> — Gold: <code>${ex.ground_truth}</code></div>
          <p style="color:var(--muted);">${(ex.question || '').replace(/</g,'&lt;')}</p>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;">
            ${Object.entries(ex.responses || {}).map(([rid, resp]) => `
              <div>
                <div><strong>${rid}</strong> · <span class="${resp.is_correct ? 'ok' : 'bad'}">${resp.is_correct ? 'CORRECT' : 'WRONG'}</span> (extracted: <code>${resp.extracted_answer ?? 'None'}</code>)</div>
                <pre>${(resp.completion || '').slice(0, 700).replace(/</g,'&lt;')}</pre>
              </div>`).join('')}
          </div>
        </div>`).join('')
      : '<p style="color:var(--muted);">Side-by-side model outputs will populate automatically from raw JSONL evaluation logs.</p>';
    });
  </script>
</body>
</html>
"""
    (site_dir / "index.html").write_text(html, encoding="utf-8")
    return site_dir / "index.html"
