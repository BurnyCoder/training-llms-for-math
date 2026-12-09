"""Global context: Zero-contamination 35M-parameter from-scratch math Transformer (Track 4).

Local explanation: Implements an airtight 0%-pretraining-contamination mechanistic control
testing Hypothesis H6 (True Dr. GRPO vs. Random0.5 Dr. GRPO vs. Matched SFT):
- `DigitMathTokenizer`: single-digit + operator vocabulary avoiding BPE multi-digit distortion.
- `AbacusEmbedding`: directly adapted from mcleish7/arithmetic/abacus.py (McLeish et al.,
  arXiv:2405.17399) adding learned within-number digit-span position embeddings.
- `generate_igsm_dag_dataset`: iGSM-inspired DAG multi-step arithmetic curriculum
  (Ye et al., arXiv:2407.20311) separating ID depth (`op <= 6`) from OOD depth (`op in 7..10`).
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from typing import Any

from math_rlvr.config import REPO_ROOT, RunConfig
from math_rlvr.logging_utils import RunLogger
from math_rlvr.trainers.common import checkpoint_dir_for_run, get_gpu_stats, seed_everything
from math_rlvr.verifiers.math_grader import grade_math_completion

# Fixed compact character/single-digit vocabulary so multi-digit numbers are never merged.
SCRATCH_VOCAB: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "+",
    "-",
    "*",
    "=",
    "(",
    ")",
    ",",
    ".",
    ":",
    ";",
    " ",
    "\n",
    "\\",
    "{",
    "}",
    "Q",
    "A",
    "v",
    "b",
    "o",
    "x",
    "e",
    "d",
    "S",
    "t",
    "p",
    "m",
    "a",
    "n",
    "s",
    "r",
    "i",
    "l",
    "f",
    "c",
    "u",
)


class DigitMathTokenizer:
    """Minimal deterministic character/digit tokenizer compatible with HF/PyTorch training."""

    def __init__(self) -> None:
        self.vocab = list(SCRATCH_VOCAB)
        self.stoi = {tok: idx for idx, tok in enumerate(self.vocab)}
        self.itos = {idx: tok for idx, tok in enumerate(self.vocab)}
        self.pad_token_id = self.stoi["<pad>"]
        self.bos_token_id = self.stoi["<bos>"]
        self.eos_token_id = self.stoi["<eos>"]
        self.unk_token_id = self.stoi["<unk>"]
        self.digit_token_ids = [self.stoi[str(d)] for d in range(10)]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.bos_token_id] if add_bos else []
        ids.extend(self.stoi.get(ch, self.unk_token_id) for ch in text)
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        special = {self.pad_token_id, self.bos_token_id, self.eos_token_id}
        chars = [
            self.itos.get(int(i), "")
            for i in ids
            if not (skip_special_tokens and int(i) in special)
        ]
        return "".join(chars)


@dataclass(frozen=True)
class IGSMProblem:
    """One synthetic DAG multi-step math problem with exact trace and final boxed integer."""

    id: str
    op_count: int
    prompt: str
    trace: str
    ground_truth: str


def generate_igsm_dag_dataset(
    size: int,
    seed: int,
    min_ops: int = 2,
    max_ops: int = 6,
    max_val: int = 30,
) -> list[IGSMProblem]:
    """Generate iGSM-inspired dependency-DAG arithmetic chains with exact step-by-step CoT."""
    rng = random.Random(seed)
    items: list[IGSMProblem] = []
    for idx in range(size):
        ops = rng.randint(min_ops, max_ops)
        vals: dict[int, int] = {}
        statements: list[str] = []
        steps: list[str] = []

        # Base leaf nodes v0, v1
        vals[0] = rng.randint(2, max_val)
        vals[1] = rng.randint(2, max_val)
        statements.append(f"v0={vals[0]}")
        statements.append(f"v1={vals[1]}")

        for k in range(2, ops + 2):
            lhs_i = rng.randrange(k)
            rhs_i = rng.randrange(k)
            op = rng.choice(["+", "-", "*"]) if k < ops + 1 else rng.choice(["+", "-"])
            a_val, b_val = vals[lhs_i], vals[rhs_i]
            # Keep products bounded so integer traces stay readable and within context length.
            if op == "*" and abs(a_val) > 25 and abs(b_val) > 25:
                op = "+"
            if op == "+":
                res = a_val + b_val
            elif op == "-":
                res = a_val - b_val
            else:
                res = a_val * b_val
            vals[k] = res
            statements.append(f"v{k}=v{lhs_i}{op}v{rhs_i}")
            steps.append(f"v{k}={a_val}{op}{b_val}={res}")

        target_node = ops + 1
        final_ans = str(vals[target_node])
        prompt = f"Q: {'; '.join(statements)}; find v{target_node}.\nA: "
        trace = "; ".join(steps) + f"; \\boxed{{{final_ans}}}"
        items.append(
            IGSMProblem(
                id=f"igsm_{seed}_{ops}_{idx}",
                op_count=ops,
                prompt=prompt,
                trace=trace,
                ground_truth=final_ans,
            )
        )
    return items


def build_abacus_module(digit_token_ids: list[int], embedding_dim: int, max_seq_length: int = 512) -> Any:
    """Construct Abacus digit-span positional embeddings (mcleish7/arithmetic/abacus.py).

    Source: https://github.com/mcleish7/arithmetic/blob/main/abacus.py (arXiv:2405.17399).
    """
    import torch
    import torch.nn as nn

    class AbacusEmbedding(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(max_seq_length, embedding_dim)
            self.register_buffer("digits", torch.tensor(digit_token_ids, dtype=torch.long), persistent=False)

        def digit_positions(self, input_ids: torch.Tensor) -> torch.Tensor:
            mask = torch.isin(input_ids, self.digits)
            shifted = torch.cat(
                [torch.zeros((mask.size(0), 1), device=input_ids.device, dtype=mask.dtype), mask[:, :-1]],
                dim=1,
            )
            starts = (shifted != mask) & mask
            seg_ids = torch.cumsum(starts.long(), dim=1)
            index = torch.arange(mask.size(1), device=input_ids.device).unsqueeze(0).expand_as(mask)
            reset = torch.zeros_like(index)
            reset = reset.scatter_add(1, seg_ids, index * starts.long())
            pos = (index - reset.gather(1, seg_ids) + 1) * mask.long()
            return pos.clamp(max=self.embedding.num_embeddings - 1)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            pos = self.digit_positions(input_ids)
            emb = self.embedding(pos)
            # Zero out non-digit token positions (position == 0) so only digits shift.
            return emb * (pos > 0).unsqueeze(-1).to(emb.dtype)

    return AbacusEmbedding()


def create_scratch_math_model(vocab_size: int = 64, use_abacus: bool = False, digit_token_ids: list[int] | None = None) -> Any:
    """Instantiate a ~35M-parameter LlamaForCausalLM from random initialization."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=512,
        intermediate_size=1536,
        num_hidden_layers=12,
        num_attention_heads=8,
        num_key_value_heads=8,
        max_position_embeddings=512,
        rms_norm_eps=1e-5,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = LlamaForCausalLM(cfg)
    if use_abacus and digit_token_ids:
        abacus = build_abacus_module(digit_token_ids, embedding_dim=cfg.hidden_size, max_seq_length=512)
        model.abacus = abacus
        orig_embed = model.model.embed_tokens

        class _EmbedWithAbacus(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.tok = orig_embed
                self.abacus = abacus

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                return self.tok(input_ids) + self.abacus(input_ids)

        model.model.embed_tokens = _EmbedWithAbacus()
    return model


def run_scratch_experiment(cfg: RunConfig, run_logger: RunLogger) -> dict[str, Any]:
    """Run Track 4 pre-training (Runs 33-34), Dr. GRPO / Random0.5 (Runs 35-36), or Matched SFT (Run 37)."""
    import torch
    import torch.nn.functional as F

    seed_everything(cfg.seed)
    start = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = DigitMathTokenizer()
    ckpt_dir = checkpoint_dir_for_run(cfg.run_id)
    final_weights = ckpt_dir / "model.pt"

    model = create_scratch_math_model(
        vocab_size=tok.vocab_size,
        use_abacus=cfg.use_abacus_embeddings,
        digit_token_ids=tok.digit_token_ids,
    ).to(device)
    if cfg.init_adapter_run_id:
        init_file = checkpoint_dir_for_run(cfg.init_adapter_run_id) / "model.pt"
        model.load_state_dict(torch.load(init_file, map_location=device, weights_only=True))
        run_logger.info(f"Loaded scratch base checkpoint from {init_file}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=0.01)

    if cfg.loss_type == "sft":
        # Pre-training (Runs 33-34: op <= 6) or matched SFT continuation (Run 37).
        max_ops = 6 if cfg.init_adapter_run_id is None else 7
        data = generate_igsm_dag_dataset(size=4000, seed=10000 + cfg.seed, min_ops=2, max_ops=max_ops)
        model.train()
        batch_size = 16
        last_loss = 0.0
        for step in range(1, cfg.max_steps + 1):
            batch = [data[(step * batch_size + i) % len(data)] for i in range(batch_size)]
            seqs = [tok.encode(ex.prompt + ex.trace, add_bos=True, add_eos=True)[:512] for ex in batch]
            max_len = max(len(s) for s in seqs)
            inp = torch.full((batch_size, max_len), tok.pad_token_id, dtype=torch.long, device=device)
            labels = torch.full((batch_size, max_len), -100, dtype=torch.long, device=device)
            for i, s in enumerate(seqs):
                inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                labels[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids=inp, attention_mask=(inp != tok.pad_token_id).long(), labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            last_loss = float(out.loss.item())
            if step % 50 == 0 or step == 1:
                run_logger.log_metrics(step=step, metrics={"loss": last_loss, **get_gpu_stats()})
    else:
        # Pure Dr. GRPO (True vs. Random0.5, active clipping num_iterations=2) on zero-contamination model!
        data = generate_igsm_dag_dataset(size=2000, seed=20000 + cfg.seed, min_ops=4, max_ops=7)
        rng_spurious = random.Random(cfg.seed)
        group_size = cfg.num_generations
        max_new = 160
        last_loss = 0.0
        for step in range(1, cfg.max_steps + 1):
            ex = data[(step - 1) % len(data)]
            p_ids = tok.encode(ex.prompt, add_bos=True)
            p_tensor = torch.tensor([p_ids] * group_size, dtype=torch.long, device=device)

            model.eval()
            with torch.inference_mode():
                gen = model.generate(
                    p_tensor,
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=1.0,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
                comp_ids = gen[:, len(p_ids) :]
                old_logits = model(input_ids=gen).logits[:, len(p_ids) - 1 : -1, :]
                old_logps = F.log_softmax(old_logits, dim=-1).gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)

            mask = (comp_ids != tok.pad_token_id).float()
            rewards: list[float] = []
            for g in range(group_size):
                comp_text = tok.decode(comp_ids[g].tolist(), skip_special_tokens=True)
                verdict = grade_math_completion(comp_text, ex.ground_truth, require_box=True)
                rew = (1.0 if verdict.is_correct else 0.0) if cfg.reward_mode == "true_math" else (1.0 if rng_spurious.random() < 0.5 else 0.0)
                rewards.append(rew)

            mean_r = sum(rewards) / len(rewards)
            # Exact Dr. GRPO advantage (r_i - mean(r), no std scaling) + constant max_new normalizer.
            adv = torch.tensor([r - mean_r for r in rewards], dtype=torch.float32, device=device).unsqueeze(1)
            model.train()
            for _ in range(cfg.num_iterations):
                cur_logits = model(input_ids=gen).logits[:, len(p_ids) - 1 : -1, :]
                cur_logps = F.log_softmax(cur_logits, dim=-1).gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp(cur_logps - old_logps)
                clipped = torch.clamp(ratio, 1.0 - cfg.epsilon, 1.0 + cfg.epsilon)
                per_tok_loss = -torch.minimum(ratio * adv, clipped * adv)
                loss = (per_tok_loss * mask).sum() / (group_size * max_new)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                last_loss = float(loss.item())

            if step % 10 == 0 or step == 1:
                run_logger.log_metrics(
                    step=step,
                    metrics={"loss": last_loss, "reward_mean": mean_r, **get_gpu_stats()},
                )

    torch.save(model.state_dict(), final_weights)

    # Evaluate ID (op <= 6) and OOD (op in 7..10, unseen larger numbers) immediately.
    eval_splits = {
        "scratch_id_op4_6": generate_igsm_dag_dataset(size=200, seed=91000, min_ops=4, max_ops=6, max_val=30),
        "scratch_ood_op7_10": generate_igsm_dag_dataset(size=200, seed=92000, min_ops=7, max_ops=10, max_val=30),
        "scratch_ood_large_val": generate_igsm_dag_dataset(size=200, seed=93000, min_ops=4, max_ops=6, max_val=99),
    }
    eval_scores: dict[str, float] = {}
    model.eval()
    with torch.inference_mode():
        for s_name, s_items in eval_splits.items():
            correct = 0
            for item in s_items:
                p_ids = tok.encode(item.prompt, add_bos=True)
                inp = torch.tensor([p_ids], dtype=torch.long, device=device)
                gen = model.generate(
                    inp,
                    max_new_tokens=200,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
                comp_text = tok.decode(gen[0, len(p_ids) :].tolist(), skip_special_tokens=True)
                if grade_math_completion(comp_text, item.ground_truth, require_box=True).is_correct:
                    correct += 1
            eval_scores[s_name] = round(correct / len(s_items), 4)

    summary = {
        "run_id": cfg.run_id,
        "paradigm": "scratch",
        "use_abacus": cfg.use_abacus_embeddings,
        "loss_type": cfg.loss_type,
        "reward_mode": cfg.reward_mode,
        "final_loss": last_loss,
        "eval_scores": eval_scores,
        "wall_seconds": round(time.monotonic() - start, 2),
        "weights_path": str(final_weights),
    }
    out_path = REPO_ROOT / "results" / "runs" / cfg.run_id / "train_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    run_logger.info(f"Scratch run {cfg.run_id} finished: {eval_scores}")
    return summary
