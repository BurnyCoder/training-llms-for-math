"""Global context: Matched-compute RFT (Track 1 baseline) and Distillation SFT (Track 2).

Local explanation:
1. `run_rft_training` implements Rejection-Sampling Fine-Tuning (Yuan et al., arXiv:2308.01825)
   matched strictly to RLVR's exact rollout/verifier query budget (`cfg.max_total_rollouts`),
   filtering base generations via `grade_math_completion` and fine-tuning LoRA via `trl.SFTTrainer`.
2. `run_sft_training` implements Track 2 high-rank LoRA distillation (`r=64, alpha=128` per
   *LoRA Without Regret*) on 8-gram-decontaminated, verified, length-filtered traces from
   `open-r1/OpenR1-Math-220k` (<=2048 tokens for Qwen2.5-Math-1.5B's 4096 context cap).
"""

from __future__ import annotations

import json
import time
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
    seed_everything,
)
from math_rlvr.verifiers.math_grader import grade_math_completion


def _train_sft_on_pairs(
    cfg: RunConfig,
    run_logger: RunLogger,
    model: Any,
    tokenizer: Any,
    pairs: list[tuple[str, str]],
    tracker: RolloutBudgetTracker,
    extra_meta: dict[str, Any] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Shared TRL SFTTrainer runner computing completion-only loss (never memorizing prompts)."""
    from trl import SFTConfig, SFTTrainer

    start = time.monotonic()
    ckpt_dir = checkpoint_dir_for_run(cfg.run_id)
    final_dir = ckpt_dir / "final"

    train_ds = Dataset.from_dict(
        {
            "prompt": [p for p, _ in pairs],
            "completion": [c for _, c in pairs],
        }
    )
    # Verified trl 1.20 SFTConfig uses `max_length` + `completion_only_loss=True` + `warmup_steps`.
    sft_args = SFTConfig(
        output_dir=str(ckpt_dir),
        seed=cfg.seed,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(0, int(cfg.max_steps * 0.05)),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        max_steps=cfg.max_steps,
        max_length=min(cfg.max_prompt_length + cfg.max_completion_length, 3072),
        completion_only_loss=True,
        packing=False,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        logging_steps=5,
        save_steps=cfg.save_steps,
        save_total_limit=2,
        report_to="none",
    )
    peft_cfg = build_lora_config(r=cfg.lora_r, alpha=cfg.lora_alpha)
    callback = build_telemetry_callback(run_logger, tracker, cfg)

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=peft_cfg,
        callbacks=[callback],
    )
    resume_ckpt = find_latest_checkpoint(ckpt_dir) if resume else None
    out = trainer.train(resume_from_checkpoint=resume_ckpt)

    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    summary: dict[str, Any] = {
        "run_id": cfg.run_id,
        "paradigm": cfg.paradigm,
        "model_id": cfg.model_id,
        "sft_examples": len(pairs),
        "global_steps": int(out.global_step),
        "training_loss": float(out.training_loss),
        "wall_seconds": round(time.monotonic() - start, 2),
        "adapter_path": str(final_dir),
        **tracker.snapshot(),
        **get_gpu_stats(),
    }
    if extra_meta:
        summary.update(extra_meta)

    out_json = REPO_ROOT / "results" / "runs" / cfg.run_id / "train_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_rft_training(cfg: RunConfig, run_logger: RunLogger, resume: bool = True) -> dict[str, Any]:
    """Sample exact matched rollout budget from base model, keep verified hits, train SFT."""
    import torch

    seed_everything(cfg.seed)
    model, tokenizer = load_model_and_tokenizer(cfg.model_id, for_training=False)
    model.eval()

    examples = load_training_pool(cfg.train_dataset, seed=cfg.seed, max_examples=1000, decontaminate=True)
    tracker = RolloutBudgetTracker(max_total_rollouts=cfg.max_total_rollouts)
    accepted_pairs: list[tuple[str, str]] = []

    from math_rlvr.eval.evaluator import get_eos_token_ids

    n_prompts = min(len(examples), max(1, cfg.max_total_rollouts // cfg.num_generations))
    run_logger.info(
        f"RFT sampling phase: {n_prompts} prompts x {cfg.num_generations} rollouts = {n_prompts * cfg.num_generations} matched rollouts."
    )
    eos_list = get_eos_token_ids(model, tokenizer)
    eos_arg = eos_list if len(eos_list) > 1 else (eos_list[0] if eos_list else tokenizer.eos_token_id)

    # Generate 4 prompts x 4 rollouts = 16 parallel sequences per GPU batch (~3.5x faster on RTX 5070).
    prompt_batch = 4
    with torch.inference_mode():
        idx = 0
        while idx < n_prompts:
            chunk = examples[idx : min(idx + prompt_batch, n_prompts)]
            prompts = [format_prompt(ex.question, cfg.template, tokenizer=tokenizer) for ex in chunk]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=cfg.max_prompt_length,
            ).to(model.device)
            try:
                gen = model.generate(
                    **enc,
                    max_new_tokens=cfg.max_completion_length,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    num_return_sequences=cfg.num_generations,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=eos_arg,
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if prompt_batch > 1:
                    prompt_batch = max(1, prompt_batch // 2)
                    continue
                raise

            prompt_len = enc["input_ids"].shape[1]
            for c_i, (ex, prompt) in enumerate(zip(chunk, prompts)):
                for g_i in range(cfg.num_generations):
                    row_idx = c_i * cfg.num_generations + g_i
                    comp = tokenizer.decode(gen[row_idx, prompt_len:], skip_special_tokens=True)
                    verdict = grade_math_completion(comp, ex.ground_truth, require_box=True)
                    tracker.total_rollouts += 1
                    tracker.total_scorable += 1
                    if verdict.is_correct:
                        tracker.total_true_correct += 1
                        accepted_pairs.append((prompt, comp + (tokenizer.eos_token or "")))
                    run_logger.log_generation(
                        phase="rft_sample",
                        step=idx + c_i,
                        example_id=f"{ex.id}_g{g_i}",
                        prompt=prompt,
                        completion=comp,
                        ground_truth=ex.ground_truth,
                        extracted_answer=verdict.extracted,
                        is_correct=verdict.is_correct,
                        reward=1.0 if verdict.is_correct else 0.0,
                    )
            idx += len(chunk)

    if not accepted_pairs:
        raise RuntimeError(f"RFT sampling produced 0 verified completions for {cfg.run_id}!")
    run_logger.info(
        f"RFT collected {len(accepted_pairs)}/{tracker.total_rollouts} verified trajectories "
        f"({100.0 * len(accepted_pairs) / max(1, tracker.total_rollouts):.1f}% accept rate)."
    )
    # Switch model to training mode with KV cache disabled for gradient checkpointing.
    model.config.use_cache = False
    model.train()
    return _train_sft_on_pairs(
        cfg=cfg,
        run_logger=run_logger,
        model=model,
        tokenizer=tokenizer,
        pairs=accepted_pairs,
        tracker=tracker,
        extra_meta={"rft_accept_rate": len(accepted_pairs) / max(1, tracker.total_rollouts)},
        resume=resume,
    )


def run_sft_training(cfg: RunConfig, run_logger: RunLogger, resume: bool = True) -> dict[str, Any]:
    """Run Track 2 Distillation SFT on length-filtered, 8-gram-decontaminated OpenR1-Math traces."""
    seed_everything(cfg.seed)
    model, tokenizer = load_model_and_tokenizer(cfg.model_id, for_training=True)
    examples = load_training_pool(
        pool_name=cfg.train_dataset,
        seed=cfg.seed,
        max_examples=2500,
        decontaminate=True,
        tokenizer=tokenizer,
        max_sft_tokens=cfg.max_completion_length,
    )
    pairs = [
        (
            format_prompt(ex.question, cfg.template, tokenizer=tokenizer),
            (ex.solution_cot or "") + (tokenizer.eos_token or ""),
        )
        for ex in examples
        if ex.solution_cot
    ]
    run_logger.info(
        f"Prepared {len(pairs)} verified length-filtered SFT traces (<={cfg.max_completion_length} tok) for {cfg.run_id}."
    )
    tracker = RolloutBudgetTracker(max_total_rollouts=0)
    return _train_sft_on_pairs(
        cfg=cfg,
        run_logger=run_logger,
        model=model,
        tokenizer=tokenizer,
        pairs=pairs,
        tracker=tracker,
        resume=resume,
    )
