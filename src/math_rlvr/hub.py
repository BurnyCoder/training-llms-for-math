"""Global context: Hugging Face Hub adapter uploader, model-card generator, and collection linker.

Local explanation: After each training/evaluation run completes, creates or updates the
corresponding model repo under `BurnyCoder/<run_id>`, generates a data-grounded Model Card
README (zero hand-typed scores), uploads LoRA/scratch weights, and attaches the repo to our
single project Hugging Face Collection (`BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, get_token

from math_rlvr.config import REPO_ROOT, RunConfig, RuntimeSettings
from math_rlvr.trainers.common import checkpoint_dir_for_run


def render_model_card(cfg: RunConfig, eval_summary: dict[str, Any] | None = None) -> str:
    """Build a YAML-fronted Hugging Face Model Card strictly from verified JSON outputs."""
    rows = []
    if eval_summary:
        for bname, bm in sorted(eval_summary.get("benchmarks", {}).items()):
            p1 = bm.get("pass_at_1_greedy", 0.0) * 100.0
            tok = bm.get("avg_completion_tokens", 0.0)
            pk = bm.get("sampled", {}).get("pass_at_16")
            pk_s = f"{pk * 100.0:.1f}%" if pk is not None else "—"
            rows.append(f"| `{bname}` | {p1:.1f}% | {pk_s} | {tok:.0f} |")
    table = (
        "| Benchmark | Greedy Pass@1 | Pass@16 (T=0.6) | Avg Tokens |\n| :--- | :-: | :-: | :-: |\n"
        + "\n".join(rows)
        if rows
        else "*Evaluation pending.*"
    )
    base_tag = f"base_model: {cfg.model_id}\n" if "/" in cfg.model_id else ""
    return (
        f"---\n"
        f"{base_tag}"
        f"license: mit\n"
        f"tags:\n"
        f"  - math\n"
        f"  - rlvr\n"
        f"  - {cfg.loss_type}\n"
        f"  - {cfg.paradigm}\n"
        f"---\n\n"
        f"# {cfg.run_id}\n\n"
        f"Trained as **Run {cfg.run_number:02d}** (`Stage {cfg.stage}`, `{cfg.category}`) in "
        f"[BurnyCoder/training-llms-for-math](https://github.com/BurnyCoder/training-llms-for-math-reinforcement-learning-drgrpo-dapo-finetuning).\n\n"
        f"- **Base Model:** `{cfg.model_id}`\n"
        f"- **Paradigm / Loss / Reward:** `{cfg.paradigm}` / `{cfg.loss_type}` / `{cfg.reward_mode}`\n"
        f"- **LoRA:** `r={cfg.lora_r}, alpha={cfg.lora_alpha}` (all linear Attention+MLP, no `lm_head`)\n"
        f"- **Seed:** `{cfg.seed}` | **LR:** `{cfg.learning_rate}` | **num_iterations:** `{cfg.num_iterations}`\n"
        f"- **Exact Diff vs. Reference:** {cfg.diff_from_reference}\n\n"
        f"## Evaluation Results (Auto-Generated From `results/`)\n\n"
        f"{table}\n"
    )


def _resolve_hf_token() -> str | None:
    """Resolve HF auth token from active HF_HOME or standard ~/.cache/huggingface/token."""
    tok = get_token()
    if tok:
        return tok
    fallback = Path.home() / ".cache" / "huggingface" / "token"
    if fallback.exists():
        raw = fallback.read_text(encoding="utf-8").strip()
        return raw or None
    return None


def upload_run_to_hf(cfg: RunConfig) -> str:
    """Upload final adapter/weights and model card to HF Hub and add to project collection."""
    settings = RuntimeSettings()
    api = HfApi(token=_resolve_hf_token())

    ckpt_dir = checkpoint_dir_for_run(cfg.run_id)
    upload_dir = ckpt_dir / "final" if (ckpt_dir / "final").exists() else ckpt_dir
    if not upload_dir.exists() or not any(upload_dir.iterdir()):
        raise FileNotFoundError(f"No trained artifacts found to upload at {upload_dir}")

    eval_path = REPO_ROOT / "results" / "evals" / cfg.run_id / "summary.json"
    eval_summary = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else None

    readme_path = upload_dir / "README.md"
    readme_path.write_text(render_model_card(cfg, eval_summary), encoding="utf-8")

    repo_id = f"{settings.hf_namespace}/math-rlvr-{cfg.run_id.lower()}"
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(upload_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {cfg.run_id} weights and evaluation card",
    )
    api.add_collection_item(
        collection_slug=settings.hf_collection_slug,
        item_id=repo_id,
        item_type="model",
        note=f"Run {cfg.run_number:02d} ({cfg.category}): {cfg.diff_from_reference[:110]}",
        exists_ok=True,
    )
    return f"https://huggingface.co/{repo_id}"
