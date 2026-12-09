"""Global context: Real-time timestamped terminal and JSONL logging for math_rlvr.

Local explanation: Enforces the project rule that every LLM prompt, raw completion,
symbolic grading verdict, and training telemetry step is written verbatim (without
truncation) to timestamped files under logs/runs/<run_id>/ and mirrored to stdout.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from math_rlvr.config import REPO_ROOT


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with millisecond precision for event logs."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class RunLogger:
    """Streams structured run events, telemetry metrics, and verbatim LLM generations."""

    def __init__(self, run_id: str, log_root: Path | None = None, echo_generations: bool = True):
        # Local explanation: Create an isolated log folder per run_id so parallel/resumed
        # runs never overwrite prior telemetry or prompt/output audit trails.
        self.run_id = run_id
        self.echo_generations = echo_generations
        base = log_root or (REPO_ROOT / "logs" / "runs")
        self.run_dir = base / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.events_path = self.run_dir / "events.log"
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.generations_path = self.run_dir / "generations.jsonl"

        # Configure a dedicated Python logger outputting both to stdout and events.log.
        self._logger = logging.getLogger(f"math_rlvr.{run_id}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        # Clear any stale handlers if the same run_id is re-initialized in one process.
        self._logger.handlers.clear()

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        file_handler = logging.FileHandler(self.events_path, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        self._logger.addHandler(stream_handler)
        self._logger.addHandler(file_handler)

    def info(self, message: str) -> None:
        """Write a timestamped informational message to terminal and events.log."""
        self._logger.info(message)

    def warning(self, message: str) -> None:
        """Write a timestamped warning message to terminal and events.log."""
        self._logger.warning(message)

    def log_metrics(self, step: int, metrics: dict[str, Any]) -> None:
        """Append one training/eval telemetry snapshot to metrics.jsonl and print summary."""
        record = {
            "timestamp": utc_now_iso(),
            "run_id": self.run_id,
            "step": int(step),
            **metrics,
        }
        with self.metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
        summary = " ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in metrics.items()
        )
        self._logger.info(f"[STEP {step}] {summary}")

    def log_generation(
        self,
        *,
        phase: str,
        step: int,
        example_id: str,
        prompt: str,
        completion: str,
        ground_truth: str,
        extracted_answer: str | None,
        is_correct: bool | None,
        reward: float | None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Persist a complete, untruncated prompt + LLM completion record to generations.jsonl."""
        record: dict[str, Any] = {
            "timestamp": utc_now_iso(),
            "run_id": self.run_id,
            "phase": phase,
            "step": int(step),
            "example_id": example_id,
            "prompt": prompt,
            "completion": completion,
            "ground_truth": ground_truth,
            "extracted_answer": extracted_answer,
            "is_correct": is_correct,
            "reward": reward,
        }
        if extra:
            record.update(extra)
        with self.generations_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()

        # Echo complete untruncated prompt and output to terminal when enabled so live logs
        # allow immediate inspection of reasoning behavior without truncation.
        if self.echo_generations:
            self._logger.info(
                f"\n================ [{self.run_id} | {phase} | step={step} | id={example_id}] ================\n"
                f"PROMPT:\n{prompt}\n"
                f"--- COMPLETION ---\n{completion}\n"
                f"--- VERDICT --- gold={ground_truth} | extracted={extracted_answer} | correct={is_correct} | reward={reward}\n"
                f"========================================================================================"
            )
