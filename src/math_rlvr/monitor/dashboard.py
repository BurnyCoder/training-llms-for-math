"""Global context: Live real-time training accuracy, reward, GPU & generation monitor.

Local explanation: Serves a self-contained FastAPI + Plotly web UI at http://127.0.0.1:8765
polling logs/runs/<run_id>/metrics.jsonl, generations.jsonl, and results/evals/ every 2.5s
so training runs can be watched live in a browser with zero external service dependency.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from math_rlvr.config import REPO_ROOT


def _tail_jsonl(path: Path, limit: int = 500) -> list[dict[str, Any]]:
    """Read up to the last `limit` valid JSON records from a live-appended JSONL file."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[dict[str, Any]] = []
    for raw in lines[-limit:]:
        raw = raw.strip()
        if not raw:
            continue
        try:
            out.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return out


def _collect_live_state(repo_root: Path) -> dict[str, Any]:
    """Scan logs/runs/ and results/evals/ to produce a JSON snapshot for the live UI."""
    runs: dict[str, Any] = {}
    logs_root = repo_root / "logs" / "runs"
    if logs_root.exists():
        for run_dir in sorted(logs_root.iterdir()):
            if not run_dir.is_dir():
                continue
            metrics = _tail_jsonl(run_dir / "metrics.jsonl", limit=1000)
            generations = _tail_jsonl(run_dir / "generations.jsonl", limit=20)
            runs[run_dir.name] = {
                "run_id": run_dir.name,
                "metrics": metrics,
                "recent_generations": list(reversed(generations)),
            }

    evals: dict[str, Any] = {}
    eval_root = repo_root / "results" / "evals"
    if eval_root.exists():
        for run_dir in sorted(eval_root.iterdir()):
            summary_file = run_dir / "summary.json"
            if summary_file.exists():
                try:
                    evals[run_dir.name] = json.loads(summary_file.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    pass

    return {"runs": runs, "evals": evals}


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Live Math RLVR Training Monitor</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root { --bg:#090d1a; --card:#121930; --border:#253257; --text:#eef3ff; --muted:#93a6cf; --accent:#38bdf8; --ok:#34d399; --bad:#f87171; }
    body { margin:0; font-family:system-ui,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }
    header { padding:16px 24px; background:#0f162a; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:16px; padding:20px; }
    .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
    select { background:#1b2544; color:var(--text); border:1px solid var(--border); padding:6px 12px; border-radius:8px; }
    .gen { border-top:1px solid var(--border); padding:10px 0; font-size:13px; }
    pre { white-space:pre-wrap; background:#0b1122; padding:10px; border-radius:8px; overflow-x:auto; max-height:220px; }
    .ok { color:var(--ok); font-weight:700; } .bad { color:var(--bad); font-weight:700; }
  </style>
</head>
<body>
  <header>
    <div><strong>Math RLVR Real-Time Monitor</strong> <span id="status" style="color:var(--muted);margin-left:12px;">Polling...</span></div>
    <div>Run: <select id="runSelect"></select></div>
  </header>
  <div class="grid">
    <div class="card"><div id="chartReward" style="height:300px;"></div></div>
    <div class="card"><div id="chartAcc" style="height:300px;"></div></div>
    <div class="card"><div id="chartLen" style="height:300px;"></div></div>
    <div class="card"><div id="chartGpu" style="height:300px;"></div></div>
  </div>
  <div style="padding:0 20px 24px;">
    <div class="card">
      <h3 style="margin-top:0;">Live Verbatim Model Outputs vs. Ground Truth</h3>
      <div id="gens"></div>
    </div>
  </div>
  <script>
    const layoutBase = (title) => ({
      title, paper_bgcolor:'#121930', plot_bgcolor:'#0b1122',
      font:{color:'#eef3ff', size:12}, margin:{t:40,r:16,b:40,l:48},
      xaxis:{gridcolor:'#1e2948'}, yaxis:{gridcolor:'#1e2948'}
    });
    let selectedRun = null;
    async function refresh() {
      const res = await fetch('/api/state');
      const data = await res.json();
      const ids = Object.keys(data.runs);
      const sel = document.getElementById('runSelect');
      if (ids.length && sel.options.length !== ids.length) {
        sel.innerHTML = ids.map(id => `<option value="${id}">${id}</option>`).join('');
        selectedRun = selectedRun || ids[ids.length - 1];
        sel.value = selectedRun;
      }
      sel.onchange = () => { selectedRun = sel.value; refresh(); };
      document.getElementById('status').textContent = `Updated ${new Date().toLocaleTimeString()} · ${ids.length} run(s)`;
      if (!selectedRun || !data.runs[selectedRun]) return;
      const m = data.runs[selectedRun].metrics || [];
      const steps = m.map(x => x.step);
      Plotly.react('chartReward', [
        {x:steps, y:m.map(x => x.reward ?? x['rewards/verifiable_accuracy_reward/mean'] ?? x.reward_mean), name:'Reward', mode:'lines+markers', line:{color:'#38bdf8'}},
        {x:steps, y:m.map(x => x.loss), name:'Loss', mode:'lines', line:{color:'#f59e0b'}}
      ], layoutBase('Training Reward & Loss'));
      Plotly.react('chartAcc', [
        {x:steps, y:m.map(x => x.cum_true_acc != null ? x.cum_true_acc * 100 : null), name:'Cumulative True Acc (%)', mode:'lines+markers', line:{color:'#34d399'}},
        {x:steps, y:m.map(x => x.cum_silent_group_rate != null ? x.cum_silent_group_rate * 100 : null), name:'Silent Group Rate (%)', mode:'lines', line:{color:'#f87171'}}
      ], layoutBase('Live True Symbolic Accuracy & Silent Groups (%)'));
      Plotly.react('chartLen', [
        {x:steps, y:m.map(x => x['completions/mean_length'] ?? x.completion_length), name:'Mean Tokens', mode:'lines+markers', line:{color:'#a78bfa'}},
        {x:steps, y:m.map(x => x.total_rollouts), name:'Total Rollouts', mode:'lines', line:{color:'#fb923c'}}
      ], layoutBase('Completion Length & Matched Rollout Count'));
      Plotly.react('chartGpu', [
        {x:steps, y:m.map(x => x.gpu_vram_used_mb ?? x.gpu_vram_alloc_mb), name:'VRAM (MiB)', mode:'lines', line:{color:'#22d3ee'}},
        {x:steps, y:m.map(x => x.gpu_temp_c), name:'GPU Temp (°C)', mode:'lines', line:{color:'#fb7185'}}
      ], layoutBase('RTX 5070 VRAM & Temperature'));

      const gens = data.runs[selectedRun].recent_generations || [];
      document.getElementById('gens').innerHTML = gens.slice(0, 6).map(g => `
        <div class="gen">
          <div><strong>${g.example_id}</strong> (${g.phase}, step ${g.step}) ·
            Gold: <code>${g.ground_truth}</code> · Extracted: <code>${g.extracted_answer ?? 'None'}</code> ·
            <span class="${g.is_correct ? 'ok' : 'bad'}">${g.is_correct ? 'CORRECT' : 'WRONG'}</span> (r=${g.reward})
          </div>
          <pre>${(g.completion || '').replace(/</g,'&lt;')}</pre>
        </div>`).join('');
    }
    refresh();
    setInterval(refresh, 2500);
  </script>
</body>
</html>
"""


def create_dashboard_app(repo_root: Path | None = None) -> FastAPI:
    """Instantiate the FastAPI application exposing live training state and dashboard UI."""
    root = repo_root or REPO_ROOT
    app = FastAPI(title="Math RLVR Real-Time Monitor")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _DASHBOARD_HTML

    @app.get("/api/state")
    def api_state() -> dict[str, Any]:
        return _collect_live_state(root)

    return app
