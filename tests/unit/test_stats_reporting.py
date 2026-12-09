"""Unit tests verifying bootstrap CIs, exact McNemar, Holm-Bonferroni, dashboard API, and build_all."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from math_rlvr.monitor.dashboard import create_dashboard_app
from math_rlvr.reporting.build_all import build_all_reports
from math_rlvr.reporting.stats import (
    bootstrap_accuracy_ci,
    cohens_h,
    holm_bonferroni_adjust,
    paired_mcnemar_bootstrap,
)


def test_bootstrap_mcnemar_and_holm_stats():
    ci = bootstrap_accuracy_ci([1] * 80 + [0] * 20, n_resamples=2000)
    assert 0.70 < ci.ci_low < ci.mean < ci.ci_high < 0.90

    a = [1] * 40 + [0] * 10
    b = [1] * 20 + [0] * 30
    comp = paired_mcnemar_bootstrap(a, b, run_a="M1", run_b="BASE", benchmark="procmath_ood", n_resamples=2000)
    assert comp.delta_pp == 40.0
    assert comp.discordant_a_only == 20
    assert comp.discordant_b_only == 0
    assert comp.mcnemar_p < 1e-4
    assert comp.cohens_h == round(cohens_h(0.8, 0.4), 4)

    adj = holm_bonferroni_adjust([0.001, 0.04, 0.02])
    assert adj[0] == 0.003
    assert adj[2] == 0.04
    assert adj[1] == 0.04


def test_dashboard_and_build_reports_end_to_end(tmp_path: Path):
    # Create minimal synthetic repo layout verifying zero-hand-typed report & site generation.
    (tmp_path / "reports" / "experiments").mkdir(parents=True)
    (tmp_path / "README.md").write_text(
        "# Test\n<!-- AUTO_RESULTS_TABLE_START -->\nold\n<!-- AUTO_RESULTS_TABLE_END -->\n"
        "<!-- AUTO_EXAMPLES_START -->\nold\n<!-- AUTO_EXAMPLES_END -->\n",
        encoding="utf-8",
    )
    (tmp_path / "reports" / "experiments" / "experiments.md").write_text(
        "<!-- AUTO_RESULTS_TABLE_START -->\nold\n<!-- AUTO_RESULTS_TABLE_END -->\n",
        encoding="utf-8",
    )

    for rid, rnum, hits in [("EVAL-BASE-QWEN25M", 1, [True, False, False, False, False, False]), ("M1-DRGRPO-QWEN25M-S42", 6, [True, True, True, True, True, False])]:
        edir = tmp_path / "results" / "evals" / rid
        edir.mkdir(parents=True)
        summary = {
            "run_id": rid,
            "run_number": rnum,
            "stage": "A" if rnum == 1 else "B",
            "category": "Base" if rnum == 1 else "Main",
            "model_id": "Qwen/Qwen2.5-Math-1.5B",
            "loss_type": "none" if rnum == 1 else "dr_grpo",
            "reward_mode": "none" if rnum == 1 else "true_math",
            "seed": 42,
            "benchmarks": {
                "procmath_ood": {
                    "pass_at_1_greedy": sum(hits) / len(hits),
                    "avg_completion_tokens": 120.0,
                    "sampled": {"pass_at_1": 0.5, "pass_at_4": 0.7, "pass_at_8": 0.8, "pass_at_16": 0.9},
                }
            },
        }
        (edir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        with (edir / "procmath_ood_greedy.jsonl").open("w", encoding="utf-8") as fh:
            for i, ok in enumerate(hits):
                fh.write(json.dumps({"id": f"ex_{i}", "question": f"2+{i}?", "ground_truth": str(2 + i), "completion": f"\\boxed{{{2+i if ok else 99}}}", "extracted_answer": str(2 + i if ok else 99), "is_correct": ok}) + "\n")

    res = build_all_reports(repo_root=tmp_path, compile_pdf=False)
    assert res["n_evaluated_runs"] == 2
    assert res["n_pairwise_tests"] == 1
    assert (tmp_path / "site" / "index.html").exists()
    assert (tmp_path / "reports" / "figures" / "twitter_summary.png").exists()
    assert (tmp_path / "reports" / "figures" / "neurips_poster.png").exists()
    assert "M1-DRGRPO-QWEN25M-S42" in (tmp_path / "README.md").read_text(encoding="utf-8")

    # Verify live FastAPI dashboard serves HTML and live state JSON.
    client = TestClient(create_dashboard_app(repo_root=tmp_path))
    assert client.get("/").status_code == 200
    state = client.get("/api/state").json()
    assert "M1-DRGRPO-QWEN25M-S42" in state["evals"]
