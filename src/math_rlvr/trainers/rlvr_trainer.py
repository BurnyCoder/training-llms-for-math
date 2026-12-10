"""Global context: Unified RLVR trainer supporting Vanilla GRPO, Dr. GRPO, DAPO, and spurious controls.

Local explanation: Wraps upstream Hugging Face `trl.GRPOTrainer` and `trl.GRPOConfig` so
loss normalization (`grpo`, `dr_grpo`, `dapo`), advantage scaling (`none`, `group`),
asymmetric Clip-Higher (`epsilon_high=0.28`), and truncated-completion masking match
`huggingface/trl` verbatim. Implements a clean subclass `DAPOFilterGRPOTrainer` adding
`verl-project/verl-recipe/dapo` dynamic silent-group filtering (`filter_groups`,
`dapo_ray_trainer.py` L251-271) with exact rollout-budget accounting.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from datasets import Dataset

from math_rlvr.config import REPO_ROOT, RunConfig
from math_rlvr.data.loaders import load_training_pool
from math_rlvr.data.templates import format_prompt
from math_rlvr.logging_utils import RunLogger
from math_rlvr.trainers.common import (
    RolloutBudgetTracker,
    build_lora_config,
    build_telemetry_callback,
    checkpoint_dir_for_run,
    find_latest_checkpoint,
    get_gpu_stats,
    load_model_and_tokenizer,
    make_logging_reward_wrapper,
    seed_everything,
)
from math_rlvr.verifiers.rewards import build_reward_funcs


def has_nonzero_group_variance(rewards: list[float], group_size: int) -> bool:
    """Return True if at least one group of size `group_size` has non-zero reward variance.

    Matches verl-project/verl-recipe/dapo/dapo_ray_trainer.py L258-265 (`std > 0`).
    """
    if group_size <= 1 or len(rewards) < group_size:
        return True
    for i in range(0, len(rewards) - group_size + 1, group_size):
        grp = rewards[i : i + group_size]
        if max(grp) > min(grp):
            return True
    return False


def build_rlvr_dataset(cfg: RunConfig, tokenizer: Any) -> Dataset:
    """Load, decontaminate, template-format, and prompt-length-filter the RLVR dataset."""
    max_ex = 32 if cfg.train_dataset == "smoke_mini" else 2000
    examples = load_training_pool(
        pool_name=cfg.train_dataset,
        seed=cfg.seed,
        max_examples=max_ex,
        decontaminate=(cfg.train_dataset != "smoke_mini"),
    )
    records: list[dict[str, str]] = []
    for ex in examples:
        prompt = format_prompt(ex.question, cfg.template, tokenizer=tokenizer)
        # Filter overly long prompts cleanly upstream (TRL 1.20 removed GRPOConfig.max_prompt_length).
        n_prompt_tok = len(tokenizer.encode(prompt, add_special_tokens=False))
        if n_prompt_tok > cfg.max_prompt_length:
            continue
        records.append(
            {
                "prompt": prompt,
                "solution": ex.ground_truth,
                "example_id": ex.id,
                "source": ex.source,
            }
        )
    if not records:
        raise RuntimeError(f"All training prompts exceeded max_prompt_length={cfg.max_prompt_length}!")
    return Dataset.from_list(records)


def run_rlvr_training(
    cfg: RunConfig,
    run_logger: RunLogger,
    rollout_func: Any | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Execute one full RLVR run (GRPO, Dr. GRPO, DAPO, spurious controls, or TIR-RLVR)."""
    from trl import GRPOConfig, GRPOTrainer

    seed_everything(cfg.seed)
    start = time.monotonic()
    ckpt_dir = checkpoint_dir_for_run(cfg.run_id)
    final_dir = ckpt_dir / "final"

    init_adapter: Path | None = None
    merge_init = False
    if cfg.init_adapter_run_id:
        init_adapter = checkpoint_dir_for_run(cfg.init_adapter_run_id) / "final"
        merge_init = True
        run_logger.info(f"Merging prior adapter from {init_adapter} before starting RLVR stage.")

    run_logger.info(
        f"Starting {cfg.run_id} | model={cfg.model_id} | loss={cfg.loss_type} | reward={cfg.reward_mode} | "
        f"scale={cfg.scale_rewards} | beta={cfg.beta} | eps=({cfg.epsilon},{cfg.epsilon_high}) | "
        f"num_iter={cfg.num_iterations} | filter_groups={cfg.filter_groups} | seed={cfg.seed}"
    )

    model, tokenizer = load_model_and_tokenizer(
        cfg.model_id,
        adapter_path=init_adapter,
        merge_adapter=merge_init,
        for_training=True,
    )
    train_ds = build_rlvr_dataset(cfg, tokenizer)
    run_logger.info(f"Loaded {len(train_ds)} decontaminated training prompts for {cfg.run_id}.")

    tracker = RolloutBudgetTracker(max_total_rollouts=cfg.max_total_rollouts)
    raw_rewards = build_reward_funcs(
        reward_mode=cfg.reward_mode,
        seed=cfg.seed,
        require_box=True,
        tokenizer=tokenizer,
        use_dapo_overlong=cfg.use_dapo_overlong_penalty,
        max_completion_length=cfg.max_completion_length,
        overlong_buffer_len=cfg.overlong_buffer_len,
    )
    # Wrap the primary reward function for verbatim generation logging & true-accuracy tracking.
    wrapped_rewards = [
        make_logging_reward_wrapper(
            raw_rewards[0],
            run_logger=run_logger,
            tracker=tracker,
            num_generations=cfg.num_generations,
        ),
        *raw_rewards[1:],
    ]

    # Configure TRL GRPOConfig strictly from verified trl 1.20 parameters.
    # Align generation_batch_size with accumulation window (rounded to a multiple of G).
    raw_window = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
    gen_bsz = max(
        cfg.num_generations,
        ((raw_window + cfg.num_generations - 1) // cfg.num_generations) * cfg.num_generations,
    )
    grpo_args = GRPOConfig(
        output_dir=str(ckpt_dir),
        seed=cfg.seed,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(0, int(cfg.max_steps * 0.05)),
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        generation_batch_size=gen_bsz,
        num_generations=cfg.num_generations,
        max_completion_length=cfg.max_completion_length,
        max_steps=cfg.max_steps,
        loss_type=cfg.loss_type,
        scale_rewards=cfg.scale_rewards,
        epsilon=cfg.epsilon,
        epsilon_high=cfg.epsilon_high,
        beta=cfg.beta,
        num_iterations=cfg.num_iterations,
        mask_truncated_completions=cfg.mask_truncated_completions,
        temperature=1.0,
        top_p=1.0,
        # Crucial for transformers 5.27 + trl 1.20: GenerationConfig().use_cache defaults to None,
        # falling back to model.config.use_cache=False (needed for grad checkpointing) and crippling
        # rollout generation speed ~3x unless explicitly enabled in generation_kwargs!
        generation_kwargs={"use_cache": True},
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        logging_steps=1,
        save_steps=cfg.save_steps,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
    )

    # Subclass GRPOTrainer solely to support DAPO dynamic silent-group resampling (filter_groups).
    # Mirrors verl-project/verl-recipe/dapo/dapo_ray_trainer.py by drawing fresh replacement
    # prompts from `train_ds` whenever a batch collapses to zero advantage variance.
    dapo_cursor = {"idx": len(train_ds) // 2}

    class DAPOFilterGRPOTrainer(GRPOTrainer):
        def _build_fresh_inputs(self, batch_len: int) -> list[dict[str, Any]]:
            g = max(1, cfg.num_generations)
            n_prompts = max(1, batch_len // g)
            fresh: list[dict[str, Any]] = []
            for _ in range(n_prompts):
                row = dict(train_ds[dapo_cursor["idx"] % len(train_ds)])
                dapo_cursor["idx"] += 1
                for _ in range(g):
                    fresh.append(dict(row))
            return fresh[:batch_len]

        def _generate_and_score_completions(self, inputs):
            out = super()._generate_and_score_completions(inputs)
            if not cfg.filter_groups:
                return out
            # Check whether advantages collapsed to zero across all groups (silent batch).
            adv = out.get("advantages")
            attempts = 1
            while (
                adv is not None
                and float(adv.abs().max().item()) < 1e-8
                and attempts < cfg.max_num_gen_batches
                and tracker.total_rollouts < cfg.max_total_rollouts
            ):
                tracker.filtered_silent_groups += 1
                attempts += 1
                fresh_inputs = self._build_fresh_inputs(len(inputs))
                out = super()._generate_and_score_completions(fresh_inputs)
                adv = out.get("advantages")
            return out

    peft_cfg = build_lora_config(r=cfg.lora_r, alpha=cfg.lora_alpha)
    callback = build_telemetry_callback(run_logger, tracker, cfg)

    trainer_cls = DAPOFilterGRPOTrainer if cfg.filter_groups else GRPOTrainer
    trainer = trainer_cls(
        model=model,
        reward_funcs=wrapped_rewards,
        args=grpo_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=peft_cfg,
        callbacks=[callback],
        rollout_func=rollout_func,
    )

    resume_ckpt = find_latest_checkpoint(ckpt_dir) if resume else None
    if resume_ckpt:
        run_logger.info(f"Resuming {cfg.run_id} from checkpoint: {resume_ckpt}")
    train_output = trainer.train(resume_from_checkpoint=resume_ckpt)

    # Persist final LoRA adapter & tokenizer cleanly to D:\AI checkpoint folder.
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    summary = {
        "run_id": cfg.run_id,
        "paradigm": cfg.paradigm,
        "model_id": cfg.model_id,
        "loss_type": cfg.loss_type,
        "reward_mode": cfg.reward_mode,
        "seed": cfg.seed,
        "global_steps": int(train_output.global_step),
        "training_loss": float(train_output.training_loss),
        "wall_seconds": round(time.monotonic() - start, 2),
        "adapter_path": str(final_dir),
        **tracker.snapshot(),
        **get_gpu_stats(),
    }
    out_json = REPO_ROOT / "results" / "runs" / cfg.run_id / "train_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    run_logger.info(f"Completed {cfg.run_id} in {summary['wall_seconds']}s -> saved to {final_dir}")
    return summary
