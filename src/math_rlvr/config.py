"""Global context: Typed runtime settings and experiment run definitions for math_rlvr.

Local explanation: Loads machine-specific storage roots (D:\\AI / /mnt/d/AI) from .env via
pydantic-settings so zero secrets or hard-coded paths leak into git, and loads the canonical
38-run experimental registry from configs/runs.yaml into validated RunConfig models.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve repository root relative to this module (src/math_rlvr/config.py -> repo root).
REPO_ROOT = Path(__file__).resolve().parents[2]
# Load .env into os.environ early so Hugging Face libraries honor HF_HOME automatically.
load_dotenv(REPO_ROOT / ".env", override=False)


class RuntimeSettings(BaseSettings):
    """Machine paths and Hub coordinates loaded from .env or process environment."""

    model_config = SettingsConfigDict(env_file=str(REPO_ROOT / ".env"), extra="ignore")

    hf_home: str = Field(default="D:/AI/shared/huggingface")
    hf_datasets_cache: str = Field(default="D:/AI/shared/huggingface/datasets")
    hf_hub_cache: str = Field(default="D:/AI/shared/huggingface/hub")
    checkpoint_root: str = Field(default="D:/AI/training-llms-for-math/checkpoints")
    wsl_hf_home: str = Field(default="/mnt/d/AI/shared/huggingface")
    wsl_checkpoint_root: str = Field(default="/mnt/d/AI/training-llms-for-math/checkpoints")
    github_repo: str = Field(default="BurnyCoder/training-llms-for-math")
    hf_namespace: str = Field(default="BurnyCoder")
    hf_collection_slug: str = Field(
        default="BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167"
    )
    dashboard_host: str = Field(default="127.0.0.1")
    dashboard_port: int = Field(default=8765)

    def active_hf_home(self) -> Path:
        """Select POSIX /mnt/d path inside WSL2 Linux or Windows D:/ path natively."""
        raw = self.wsl_hf_home if os.name == "posix" else self.hf_home
        return Path(raw)

    def active_checkpoint_root(self) -> Path:
        """Select OS-appropriate checkpoint root directory on external D:\\AI storage."""
        raw = self.wsl_checkpoint_root if os.name == "posix" else self.checkpoint_root
        return Path(raw)

    def configure_hf_env(self) -> None:
        """Export HF cache env vars so transformers/datasets never download onto C:."""
        hf_home = self.active_hf_home()
        os.environ["HF_HOME"] = str(hf_home)
        os.environ["HF_DATASETS_CACHE"] = str(hf_home / "datasets")
        os.environ["HF_HUB_CACHE"] = str(hf_home / "hub")


class RunConfig(BaseModel):
    """Typed specification for one experimental run (Run 00 through Run 37)."""

    run_number: int = Field(ge=0)
    run_id: str
    stage: Literal["A", "B", "C", "D", "E", "F", "G", "H"]
    category: str
    paradigm: Literal["smoke", "eval_only", "rlvr", "rft", "sft", "sft_rlvr", "tir_rlvr", "scratch"]
    model_id: str
    init_adapter_run_id: str | None = None
    template: Literal[
        "qwen_math", "r1", "tir_base_0309", "qwen3_nothink", "qwen3_think", "llama3_chat", "scratch_digit"
    ] = "qwen_math"
    loss_type: Literal["dr_grpo", "dapo", "grpo", "sft", "none"] = "dr_grpo"
    reward_mode: Literal["true_math", "random0.5", "box_only_format", "none"] = "true_math"
    scale_rewards: Literal["none", "group", "batch"] = "none"
    epsilon: float = 0.2
    epsilon_high: float = 0.2
    beta: float = 0.0
    num_iterations: int = 2
    mask_truncated_completions: bool = False
    use_dapo_overlong_penalty: bool = False
    overlong_buffer_len: int = 256
    filter_groups: bool = False
    max_num_gen_batches: int = 3
    lora_r: int = 16
    lora_alpha: int = 32
    learning_rate: float = 2e-5
    num_generations: int = 4
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    max_prompt_length: int = 400
    max_completion_length: int = 1024
    # Exact Track 1 rollout-budget parity: (240 / num_iterations=2) * gen_bsz(16) = 1,920 rollouts (~1.6h/run on RTX 5070).
    max_steps: int = 240
    max_total_rollouts: int = 1920
    save_steps: int = 40
    seed: int = 42
    train_dataset: str = "mix_train"
    eval_tiers: list[str] = Field(default_factory=lambda: ["A", "B", "C"])
    tir_max_calls: int = 3
    use_abacus_embeddings: bool = False
    hypothesis_tags: list[str] = Field(default_factory=list)
    diff_from_reference: str = ""


def load_run_registry(config_path: Path | None = None) -> dict[str, RunConfig]:
    """Read configs/runs.yaml and return an ordered mapping of run_id -> RunConfig."""
    path = config_path or (REPO_ROOT / "configs" / "runs.yaml")
    # Safe YAML load prevents arbitrary object construction from config files.
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    runs: dict[str, RunConfig] = {}
    for entry in raw.get("runs", []):
        cfg = RunConfig.model_validate(entry)
        runs[cfg.run_id] = cfg
    return runs


def get_run_config(run_id: str, config_path: Path | None = None) -> RunConfig:
    """Look up a single RunConfig by exact run_id, failing loudly if unknown."""
    registry = load_run_registry(config_path)
    if run_id not in registry:
        available = ", ".join(registry.keys())
        raise KeyError(f"Unknown run_id '{run_id}'. Available runs: {available}")
    return registry[run_id]
