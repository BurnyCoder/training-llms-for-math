"""Global context: Tool-Integrated Reasoning (TIR) multi-turn rollout engine for Track 3.

Local explanation: Implements GAIR-NLP/ToRL (Li et al., arXiv:2503.23383) and ReTool
(Feng et al., arXiv:2504.11536) directly on top of upstream Hugging Face `trl.GRPOTrainer`
using TRL's native `rollout_func` + `env_mask` interface (grpo_trainer.py L2515-2516,
L2762, L3205). Generation pauses at ToRL's exact stop delimiter `stop=["```output"]`,
executes the preceding ```python block in our AST-restricted SymPy sandbox, injects
`\n{stdout_or_err}\n```\n` with `env_mask = 0` (excluding external sandbox tokens from
policy gradient updates), and continues for up to `tir_max_calls` turns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from math_rlvr.config import RunConfig
from math_rlvr.logging_utils import RunLogger
from math_rlvr.sandbox.python_executor import execute_python_math, extract_python_blocks
from math_rlvr.trainers.rlvr_trainer import run_rlvr_training

# Exact observation delimiter from GAIR-NLP/ToRL/verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py L77.
TORL_OBS_START = "```output"


@dataclass
class TIRTrace:
    """One completed multi-turn Tool-Integrated Reasoning trajectory with token-level mask."""

    full_completion_text: str
    completion_ids: list[int]
    env_mask: list[int]  # 1 = model-generated reasoning/code token, 0 = sandbox observation token.
    tool_calls: int
    tool_errors: int


def generate_tir_trajectory(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    max_new_tokens: int = 1536,
    max_calls: int = 3,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> TIRTrace:
    """Run one multi-turn ToRL generation interleaving model tokens with Python/SymPy sandbox output."""
    import torch

    prompt_ids: list[int] = tokenizer.encode(prompt_text, add_special_tokens=False)
    completion_ids: list[int] = []
    env_mask: list[int] = []
    tool_calls = 0
    tool_errors = 0

    # Context cap respecting Qwen2.5-Math-1.5B's verified 4096 max_position_embeddings.
    max_pos = int(getattr(model.config, "max_position_embeddings", 4096))
    do_sample = temperature > 0.0

    for turn in range(max_calls + 1):
        remaining_gen = max_new_tokens - len(completion_ids)
        remaining_ctx = max_pos - (len(prompt_ids) + len(completion_ids)) - 16
        step_budget = min(remaining_gen, remaining_ctx)
        if step_budget <= 8:
            break

        input_ids = torch.tensor([prompt_ids + completion_ids], dtype=torch.long, device=model.device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": step_budget,
            "do_sample": do_sample,
            "use_cache": True,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "stop_strings": [TORL_OBS_START],
            "tokenizer": tokenizer,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        with torch.inference_mode():
            out_ids = model.generate(input_ids=input_ids, **gen_kwargs)

        new_tokens = out_ids[0, input_ids.shape[1] :].tolist()
        if not new_tokens:
            break
        completion_ids.extend(new_tokens)
        env_mask.extend([1] * len(new_tokens))

        decoded_so_far = tokenizer.decode(completion_ids, skip_special_tokens=False)
        # Trigger sandbox execution only when model emitted ```output and tool budget remains.
        if decoded_so_far.rstrip().endswith(TORL_OBS_START) and turn < max_calls:
            blocks = extract_python_blocks(decoded_so_far)
            if blocks:
                tool_calls += 1
                res = execute_python_math(blocks[-1], timeout_seconds=2.5)
                if not res.ok:
                    tool_errors += 1
                    obs_body = res.stderr or "ExecutionError"
                else:
                    obs_body = res.stdout or "(no stdout)"
                obs_text = f"\n{obs_body}\n```\n"
                obs_ids = tokenizer.encode(obs_text, add_special_tokens=False)
                completion_ids.extend(obs_ids)
                # Mask sandbox observation tokens from RLVR loss (exact ToRL/ReTool & TRL env_mask=0).
                env_mask.extend([0] * len(obs_ids))
                continue
        break

    full_text = tokenizer.decode(completion_ids, skip_special_tokens=True)
    return TIRTrace(
        full_completion_text=full_text,
        completion_ids=completion_ids,
        env_mask=env_mask,
        tool_calls=tool_calls,
        tool_errors=tool_errors,
    )


def build_tir_rollout_func(cfg: RunConfig, run_logger: RunLogger) -> Callable[[list[str], Any], dict[str, Any]]:
    """Create a TRL GRPOTrainer `rollout_func` returning prompt_ids, completion_ids, logprobs, env_mask."""
    import torch

    def tir_rollout_func(prompts: list[str], trainer: Any) -> dict[str, Any]:
        model = trainer.accelerator.unwrap_model(trainer.model)
        tokenizer = trainer.processing_class
        was_training = model.training
        model.eval()

        prompt_ids_batch: list[list[int]] = []
        completion_ids_batch: list[list[int]] = []
        logprobs_batch: list[list[float]] = []
        env_mask_batch: list[list[int]] = []

        for prompt in prompts:
            p_ids = tokenizer.encode(prompt, add_special_tokens=False)
            trace = generate_tir_trajectory(
                model=model,
                tokenizer=tokenizer,
                prompt_text=prompt,
                max_new_tokens=cfg.max_completion_length,
                max_calls=cfg.tir_max_calls,
                temperature=1.0,
                top_p=1.0,
            )
            if not trace.completion_ids:
                # Guard against degenerate zero-token generation so TRL logprob slicing never fails.
                eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
                trace.completion_ids = [int(eos_id)]
                trace.env_mask = [1]
            # Compute token log-probabilities under the sampling policy for TRL's required key.
            full_ids = torch.tensor([p_ids + trace.completion_ids], dtype=torch.long, device=model.device)
            with torch.inference_mode():
                logits = model(input_ids=full_ids).logits[:, len(p_ids) - 1 : -1, :]
                log_probs = torch.log_softmax(logits, dim=-1)
                comp_t = torch.tensor(trace.completion_ids, dtype=torch.long, device=model.device)
                tok_logps = log_probs[0].gather(-1, comp_t.unsqueeze(-1)).squeeze(-1).tolist()

            prompt_ids_batch.append(p_ids)
            completion_ids_batch.append(trace.completion_ids)
            logprobs_batch.append(tok_logps)
            env_mask_batch.append(trace.env_mask)

        if was_training:
            model.train()

        return {
            "prompt_ids": prompt_ids_batch,
            "completion_ids": completion_ids_batch,
            "logprobs": logprobs_batch,
            "env_mask": env_mask_batch,
        }

    return tir_rollout_func


def run_tir_rlvr_training(cfg: RunConfig, run_logger: RunLogger, resume: bool = True) -> dict[str, Any]:
    """Run Track 3 Tool-Integrated RLVR reusing upstream TRL GRPOTrainer via rollout_func."""
    rollout_fn = build_tir_rollout_func(cfg, run_logger)
    return run_rlvr_training(cfg=cfg, run_logger=run_logger, rollout_func=rollout_fn, resume=resume)
