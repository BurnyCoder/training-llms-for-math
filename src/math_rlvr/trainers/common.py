"""Global context: Shared model loading, LoRA config, telemetry, and checkpoint helpers.

Local explanation: Centralizes VRAM-safe bf16 loading for the RTX 5070 Laptop 8 GB GPU,
all-linear LoRA construction following Thinking Machines Lab's 'LoRA Without Regret'
(excluding lm_head per TRL grpo_trainer.py L911-918), resumable checkpoint lookup, GPU
hardware monitoring, and verbatim rollout logging / compute-budget fairness callbacks.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from math_rlvr.config import RunConfig, RuntimeSettings
from math_rlvr.logging_utils import RunLogger
from math_rlvr.verifiers.math_grader import grade_math_completion

# Target ALL linear Attention + MLP projections (never attention-only; never lm_head per TRL).
# Sources: https://thinkingmachines.ai/blog/lora/ and trl/trainer/grpo_trainer.py L911-918.
ALL_LINEAR_LORA_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def checkpoint_dir_for_run(run_id: str) -> Path:
    """Return the D:\\AI (or /mnt/d/AI) checkpoint directory for a run, creating it if needed."""
    root = RuntimeSettings().active_checkpoint_root()
    path = root / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_latest_checkpoint(ckpt_dir: Path) -> str | None:
    """Return path to the highest-numbered `checkpoint-<step>` directory for OS-restart resume."""
    if not ckpt_dir.exists():
        return None
    best_step = -1
    best_path: Path | None = None
    for child in ckpt_dir.iterdir():
        if child.is_dir():
            m = re.fullmatch(r"checkpoint-(\d+)", child.name)
            if m and int(m.group(1)) > best_step:
                best_step = int(m.group(1))
                best_path = child
    return str(best_path) if best_path is not None else None


def get_gpu_stats() -> dict[str, float]:
    """Query live GPU VRAM allocated/peak (MiB) and nvidia-smi temperature/utilization safely."""
    stats: dict[str, float] = {}
    try:
        import torch

        if torch.cuda.is_available():
            stats["gpu_vram_alloc_mb"] = round(torch.cuda.memory_allocated() / (1024**2), 1)
            stats["gpu_vram_peak_mb"] = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        first = out.splitlines()[0].split(",")
        stats["gpu_vram_used_mb"] = float(first[0].strip())
        stats["gpu_temp_c"] = float(first[1].strip())
        stats["gpu_util_pct"] = float(first[2].strip())
    except Exception:
        pass
    return stats


def build_lora_config(r: int = 16, alpha: int = 32, dropout: float = 0.0) -> Any:
    """Create a PEFT LoraConfig targeting all Attention + MLP linear projections."""
    from peft import LoraConfig

    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(ALL_LINEAR_LORA_MODULES),
    )


def load_model_and_tokenizer(
    model_id: str,
    adapter_path: str | Path | None = None,
    merge_adapter: bool = False,
    for_training: bool = False,
) -> tuple[Any, Any]:
    """Load HF causal LM and tokenizer in bf16 with left padding and optional LoRA adapter."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    RuntimeSettings().configure_hf_env()

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    # Left-padding is mandatory for batched autoregressive generation in eval and RLVR rollouts.
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    load_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "low_cpu_mem_usage": True,
    }
    if torch.cuda.is_available():
        load_kwargs["device_map"] = {"": 0}
        # Use PyTorch SDPA (native Flash/MemEfficient kernels on Blackwell sm_120 without extra builds).
        load_kwargs["attn_implementation"] = "sdpa"

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    if for_training:
        # Disable KV cache during backward pass when gradient checkpointing is active.
        model.config.use_cache = False

    if adapter_path is not None and Path(adapter_path).exists():
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=for_training and not merge_adapter)
        if merge_adapter:
            model = model.merge_and_unload()

    return model, tokenizer


class RolloutBudgetTracker:
    """Shared mutable counter tracking total rollouts, true accuracy, and silent groups."""

    def __init__(self, max_total_rollouts: int):
        self.max_total_rollouts = max_total_rollouts
        self.total_rollouts = 0
        self.total_true_correct = 0
        self.total_scorable = 0
        self.total_groups = 0
        self.silent_groups = 0
        self.filtered_silent_groups = 0
        self.step_hint = 0

    def snapshot(self) -> dict[str, float | int]:
        """Return cumulative compute & verification telemetry for logging."""
        true_acc = (self.total_true_correct / self.total_scorable) if self.total_scorable > 0 else 0.0
        silent_rate = (self.silent_groups / self.total_groups) if self.total_groups > 0 else 0.0
        return {
            "total_rollouts": self.total_rollouts,
            "cum_true_acc": round(true_acc, 4),
            "cum_silent_group_rate": round(silent_rate, 4),
            "filtered_silent_groups": self.filtered_silent_groups,
        }


def make_logging_reward_wrapper(
    reward_fn: Callable[..., list[float | None]],
    run_logger: RunLogger,
    tracker: RolloutBudgetTracker,
    num_generations: int,
    log_every_n_rollouts: int = 1,
) -> Callable[..., list[float | None]]:
    """Wrap a TRL reward callable to log verbatim prompts/outputs and compute true accuracy."""

    def wrapped(completions: list[Any], prompts: list[Any] | None = None, **kwargs: Any) -> list[float | None]:
        rewards = reward_fn(completions=completions, prompts=prompts, **kwargs)
        solutions = kwargs.get("solution") or [""] * len(completions)
        example_ids = kwargs.get("example_id") or [f"item_{tracker.total_rollouts + i}" for i in range(len(completions))]

        # Measure group variance / silent-group fraction for every group of size G.
        if num_generations > 1 and len(rewards) >= num_generations:
            for g_start in range(0, len(rewards) - num_generations + 1, num_generations):
                grp = [r for r in rewards[g_start : g_start + num_generations] if r is not None]
                if grp:
                    tracker.total_groups += 1
                    if max(grp) == min(grp):
                        tracker.silent_groups += 1

        for idx, (comp, rew) in enumerate(zip(completions, rewards)):
            tracker.total_rollouts += 1
            text = comp[-1]["content"] if isinstance(comp, list) and comp and isinstance(comp[0], dict) else str(comp)
            prompt_str = (
                prompts[idx][-1]["content"]
                if prompts and isinstance(prompts[idx], list) and prompts[idx] and isinstance(prompts[idx][0], dict)
                else (str(prompts[idx]) if prompts and idx < len(prompts) else "")
            )
            gold = str(solutions[idx]) if idx < len(solutions) else ""
            # Always evaluate true symbolic correctness even during spurious controls so
            # live monitoring tracks real accuracy trajectories alongside training reward!
            verdict = grade_math_completion(text, gold, require_box=False) if gold else None
            if verdict is not None and verdict.is_correct is not None:
                tracker.total_scorable += 1
                if verdict.is_correct:
                    tracker.total_true_correct += 1

            if tracker.total_rollouts % max(1, log_every_n_rollouts) == 0:
                run_logger.log_generation(
                    phase="train_rollout",
                    step=tracker.step_hint,
                    example_id=str(example_ids[idx]) if idx < len(example_ids) else f"rollout_{tracker.total_rollouts}",
                    prompt=prompt_str,
                    completion=text,
                    ground_truth=gold,
                    extracted_answer=verdict.extracted if verdict else None,
                    is_correct=verdict.is_correct if verdict else None,
                    reward=rew,
                )
        return rewards

    wrapped.__name__ = getattr(reward_fn, "__name__", "reward_fn")
    return wrapped


def build_telemetry_callback(
    run_logger: RunLogger,
    tracker: RolloutBudgetTracker,
    cfg: RunConfig,
) -> Any:
    """Create a Hugging Face TrainerCallback logging step metrics + enforcing rollout budget."""
    from transformers import TrainerCallback

    start_time = time.monotonic()

    class MathTelemetryCallback(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            tracker.step_hint = int(state.global_step)
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return control
            payload: dict[str, Any] = {
                k: float(v) if isinstance(v, (int, float)) else v
                for k, v in logs.items()
                if isinstance(v, (int, float, str, bool))
            }
            payload["wall_seconds"] = round(time.monotonic() - start_time, 1)
            payload.update(tracker.snapshot())
            payload.update(get_gpu_stats())
            run_logger.log_metrics(step=int(state.global_step), metrics=payload)
            return control

        def on_step_end(self, args, state, control, **kwargs):
            # Red-Team Finding 2: enforce matched rollout-budget cap across DAPO & Dr. GRPO.
            if cfg.max_total_rollouts > 0 and tracker.total_rollouts >= cfg.max_total_rollouts:
                run_logger.info(
                    f"Reached matched rollout budget ({tracker.total_rollouts} >= {cfg.max_total_rollouts}); stopping cleanly."
                )
                control.should_training_stop = True
            return control

    return MathTelemetryCallback()


def seed_everything(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducible runs."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
