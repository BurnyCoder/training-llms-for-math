"""Global context: Single readable CLI wrapper dispatching every modular phase of math_rlvr.

Local explanation: Keeps all heavy implementation logic hidden in subpackages (`data`,
`verifiers`, `sandbox`, `trainers`, `eval`, `monitor`, `reporting`, `hub`) and exposes clean
subcommands: `list-runs`, `prepare-data`, `train`, `evaluate`, `run`, `upload-hf`,
`dashboard`, and `build-reports`.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from math_rlvr.config import RuntimeSettings, get_run_config, load_run_registry
from math_rlvr.logging_utils import RunLogger


def _cmd_list_runs(_args: argparse.Namespace) -> None:
    """Print the ordered 38-run matrix from configs/runs.yaml."""
    reg = load_run_registry()
    for cfg in reg.values():
        print(
            f"[{cfg.run_number:02d}] {cfg.run_id:<28} | Stage {cfg.stage} | {cfg.paradigm:<9} | "
            f"{cfg.model_id:<30} | {cfg.loss_type}/{cfg.reward_mode} | seed={cfg.seed}"
        )


def _cmd_prepare_data(args: argparse.Namespace) -> None:
    """Download datasets to D:\\AI, build ProcMath splits, and run 8-gram decontamination audit."""
    from math_rlvr.data.loaders import load_training_pool

    RuntimeSettings().configure_hf_env()
    rows = load_training_pool(args.pool, seed=args.seed, decontaminate=True)
    print(f"Prepared and 8-gram-decontaminated pool '{args.pool}': {len(rows)} clean training examples.")


def _cmd_train(args: argparse.Namespace) -> None:
    """Dispatch the requested RunConfig to the appropriate modular trainer engine."""
    cfg = get_run_config(args.run_id)
    if args.max_steps is not None:
        cfg = cfg.model_copy(update={"max_steps": args.max_steps})
    if args.max_total_rollouts is not None:
        cfg = cfg.model_copy(update={"max_total_rollouts": args.max_total_rollouts})

    logger = RunLogger(cfg.run_id, echo_generations=not args.quiet_generations)

    if cfg.paradigm in {"rlvr", "smoke"}:
        from math_rlvr.trainers.rlvr_trainer import run_rlvr_training

        summary = run_rlvr_training(cfg, logger, resume=not args.no_resume)
    elif cfg.paradigm == "rft":
        from math_rlvr.trainers.rft_sft_trainer import run_rft_training

        summary = run_rft_training(cfg, logger, resume=not args.no_resume)
    elif cfg.paradigm == "sft":
        from math_rlvr.trainers.rft_sft_trainer import run_sft_training

        summary = run_sft_training(cfg, logger, resume=not args.no_resume)
    elif cfg.paradigm == "sft_rlvr":
        from math_rlvr.trainers.rft_sft_trainer import run_sft_training
        from math_rlvr.trainers.rlvr_trainer import run_rlvr_training

        if cfg.init_adapter_run_id is None:
            # Run inline SFT warm-start stage first when no external SFT run_id is referenced (matches Run 27 specs).
            sft_cfg = cfg.model_copy(
                update={
                    "run_id": f"{cfg.run_id}-SFTSTAGE",
                    "paradigm": "sft",
                    "loss_type": "sft",
                    "learning_rate": 5.0e-5,
                    "max_completion_length": 2048,
                    "max_steps": 200,
                }
            )
            run_sft_training(sft_cfg, RunLogger(sft_cfg.run_id, echo_generations=False), resume=not args.no_resume)
            cfg = cfg.model_copy(
                update={
                    "init_adapter_run_id": sft_cfg.run_id,
                    "lora_r": 16,
                    "lora_alpha": 32,
                    "train_dataset": "mix_train",
                }
            )
        summary = run_rlvr_training(cfg, logger, resume=not args.no_resume)
    elif cfg.paradigm == "tir_rlvr":
        from math_rlvr.trainers.tir_trainer import run_tir_rlvr_training

        summary = run_tir_rlvr_training(cfg, logger, resume=not args.no_resume)
    elif cfg.paradigm == "scratch":
        from math_rlvr.trainers.scratch_transformer import run_scratch_experiment

        summary = run_scratch_experiment(cfg, logger)
    else:
        raise ValueError(f"Run '{cfg.run_id}' has paradigm='{cfg.paradigm}' (use 'evaluate' instead).")
    print(json.dumps(summary, indent=2))


def _cmd_evaluate(args: argparse.Namespace) -> None:
    """Run batched Pass@1 / Maj@8 / Pass@k evaluation for any run_id."""
    from math_rlvr.eval.evaluator import evaluate_run

    cfg = get_run_config(args.run_id)
    logger = RunLogger(cfg.run_id, echo_generations=not args.quiet_generations)
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()] if args.benchmarks else None
    pk_benches = (
        []
        if args.passk_benchmarks is not None and args.passk_benchmarks.strip().lower() in {"", "none"}
        else (
            [b.strip() for b in args.passk_benchmarks.split(",") if b.strip()]
            if args.passk_benchmarks is not None
            else None
        )
    )
    summary = evaluate_run(
        cfg=cfg,
        run_logger=logger,
        benchmarks=benches,
        max_samples_per_bench=args.max_samples,
        pass_at_k_benchmarks=pk_benches,
        pass_at_k_samples=args.passk_samples,
        pass_at_k_max_problems=args.passk_max_problems,
        batch_size=args.batch_size,
    )
    print(json.dumps(summary, indent=2))


def _cmd_run(args: argparse.Namespace) -> None:
    """End-to-end phase wrapper: train (if applicable) -> evaluate -> rebuild reports."""
    cfg = get_run_config(args.run_id)
    if cfg.paradigm != "eval_only":
        _cmd_train(args)
    if cfg.paradigm != "scratch":
        _cmd_evaluate(args)
    if args.build_reports:
        from math_rlvr.reporting.build_all import build_all_reports

        res = build_all_reports(compile_pdf=not args.skip_pdf)
        print(json.dumps(res, indent=2))


def _cmd_upload_hf(args: argparse.Namespace) -> None:
    """Upload a trained run's adapter/weights + auto-generated card to Hugging Face Collection."""
    from math_rlvr.hub import upload_run_to_hf

    cfg = get_run_config(args.run_id)
    url = upload_run_to_hf(cfg)
    print(f"Uploaded {cfg.run_id} and linked to collection: {url}")


def _cmd_dashboard(args: argparse.Namespace) -> None:
    """Launch the real-time FastAPI training monitor dashboard."""
    import uvicorn

    from math_rlvr.monitor.dashboard import create_dashboard_app

    settings = RuntimeSettings()
    host = args.host or settings.dashboard_host
    port = args.port or settings.dashboard_port
    uvicorn.run(create_dashboard_app(), host=host, port=port, log_level="info")


def _cmd_build_reports(args: argparse.Namespace) -> None:
    """Regenerate all statistics, figures, tables, paper.pdf, README, and GitHub Pages site."""
    from math_rlvr.reporting.build_all import build_all_reports

    res = build_all_reports(compile_pdf=not args.skip_pdf)
    print(json.dumps(res, indent=2))


def build_parser() -> argparse.ArgumentParser:
    """Construct top-level CLI parser with modular subcommands."""
    parser = argparse.ArgumentParser(prog="math-rlvr", description="Controlled Math LLM Training & Eval Suite")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-runs", help="Display all 38 ordered runs")
    p_list.set_defaults(func=_cmd_list_runs)

    p_prep = sub.add_parser("prepare-data", help="Build and 8-gram-decontaminate a training pool")
    p_prep.add_argument("--pool", default="mix_train")
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.set_defaults(func=_cmd_prepare_data)

    def add_train_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--run-id", required=True)
        p.add_argument("--max-steps", type=int, default=None)
        p.add_argument("--max-total-rollouts", type=int, default=None)
        p.add_argument("--no-resume", action="store_true")
        p.add_argument("--quiet-generations", action="store_true")

    def add_eval_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--benchmarks", default=None, help="Comma-separated benchmark names")
        p.add_argument("--max-samples", type=int, default=None)
        p.add_argument("--passk-benchmarks", default=None, help="Comma-separated Pass@k benchmarks (empty string disables)")
        p.add_argument("--passk-samples", type=int, default=16)
        p.add_argument("--passk-max-problems", type=int, default=None)
        p.add_argument("--batch-size", type=int, default=8)

    p_train = sub.add_parser("train", help="Train a single configured run_id")
    add_train_args(p_train)
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate a trained or untrained run_id")
    p_eval.add_argument("--run-id", required=True)
    p_eval.add_argument("--quiet-generations", action="store_true")
    add_eval_args(p_eval)
    p_eval.set_defaults(func=_cmd_evaluate)

    p_run = sub.add_parser("run", help="Run full train + evaluate (+ optional report rebuild)")
    add_train_args(p_run)
    add_eval_args(p_run)
    p_run.add_argument("--build-reports", action="store_true")
    p_run.add_argument("--skip-pdf", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_hf = sub.add_parser("upload-hf", help="Upload trained adapter & model card to HF Collection")
    p_hf.add_argument("--run-id", required=True)
    p_hf.set_defaults(func=_cmd_upload_hf)

    p_dash = sub.add_parser("dashboard", help="Serve real-time FastAPI training dashboard")
    p_dash.add_argument("--host", default=None)
    p_dash.add_argument("--port", type=int, default=None)
    p_dash.set_defaults(func=_cmd_dashboard)

    p_rep = sub.add_parser("build-reports", help="Rebuild all stats, figures, paper.pdf, README, and site/")
    p_rep.add_argument("--skip-pdf", action="store_true")
    p_rep.set_defaults(func=_cmd_build_reports)

    return parser


def app(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint registered in pyproject.toml as `math-rlvr`."""
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    app(sys.argv[1:])
