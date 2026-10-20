"""Tests for tools/analyze_e2b.py (plan v2): realizable 2-attempt rules, the 120-task model, time fit, verdicts."""
import importlib.util
import json
import os
import sys
import uuid

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import analyze_e2b  # noqa: E402

DESIGN = json.load(open(os.path.join(ROOT, "analysis", "2026-10-18", "e2b_design.json")))
PER_OUTPUT_PATH = os.path.join(ROOT, "analysis", "2026-10-18", "nvarc_eval_per_output.json")
DATA = os.path.join(ROOT, "data", "arc-prize-2026")
per_output = json.load(open(PER_OUTPUT_PATH)) if os.path.exists(PER_OUTPUT_PATH) else None
needs_data = pytest.mark.skipif(per_output is None or not os.path.exists(DATA),
                                reason="needs analysis/2026-10-18/nvarc_eval_per_output.json and competition data")


def kernel_module():
    path = os.path.join(ROOT, "kernels", "e2b-qwen-budget-curve", "e2b_qwen_budget_curve.py")
    spec = importlib.util.spec_from_file_location(f"kernel_{uuid.uuid4().hex}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_answer_rule_matches_the_kernel():
    kernel = kernel_module()
    records = [{"reasoning_tokens": 100, "natural_parsed": True, "natural_correct": True, "natural_grid": [[1]],
                "forced": {"50": {"correct": False, "parsed": True, "grid": [[2]]}}},
               {"reasoning_tokens": 80, "natural_parsed": False, "forced": {"80": {"correct": True, "grid": [[3]]}}},
               {"reasoning_tokens": 90, "natural_parsed": False, "forced": {"50": {"error": "x", "infra": "timeout"}}},
               {"natural_parsed": True, "natural_correct": True, "completion_tokens": 60, "forced": {}}]
    for record in records:
        for budget in (20, 50, 64, 96, 128):
            assert analyze_e2b.answer_at(record, budget)[0] == kernel.answer_at(record, budget)
    assert analyze_e2b.answer_at(records[0], 50) == (False, [[2]])
    assert analyze_e2b.answer_at(records[2], 50) == (None, None)                    # an infra error is not an answer
    assert analyze_e2b.answer_at(records[3], 64) == (True, None)                    # natural answer without forcing


def test_hybrid_rules_on_single_outputs():
    hit = analyze_e2b.hybrid_hit
    solved_by_second = {"a1": False, "a2": True, "g1": [[1]], "g2": [[2]],
                        "pool": [{"grid": [[1]]}, {"grid": [[2]]}, {"grid": [[3]]}]}
    unsolved = {"a1": False, "a2": False, "g1": [[1]], "g2": [[2]], "pool": [{"grid": [[1]]}, {"grid": [[9]]}]}
    assert hit("qa", {"a1": True, "a2": False}, False, [[5]], False)              # attempt_1 always stays
    assert not hit("qa", solved_by_second, False, [[5]], False)                    # Qwen displaces a right attempt_2
    assert hit("qa", solved_by_second, None, None, False)                          # no Qwen grid: attempt_2 stays
    assert hit("qa", solved_by_second, False, [[1]], False)                        # Qwen repeats attempt_1: attempt_2
    assert hit("qg", solved_by_second, False, [[5]], False)                        # gate closed: attempt_2 stays
    assert not hit("qg", solved_by_second, False, [[5]], True)
    assert hit("qg", unsolved, True, [[7]], True) and not hit("qg", unsolved, True, [[7]], False)
    assert hit("ag", unsolved, True, [[9]], False)                                 # agreement opens a closed gate
    assert not hit("ag", solved_by_second, False, [[3]], False)                    # a wrong pool match displaces
    assert hit("oracle", unsolved, True, [[7]], False) and not hit("nvarc", unsolved, True, [[7]], False)


@needs_data
def test_model_reproduces_the_exact_ceilings():
    score = analyze_e2b.model_score
    perfect = {"qwen_only": 1.0, "both": 1.0}
    assert round(score(per_output, "defiaudit", "nvarc", None, {}, 0, 0, 0), 2) == 29.86
    assert round(score(per_output, "defiaudit", "qa", None, perfect, 0, 0, 0), 2) == 48.19
    assert round(score(per_output, "defiaudit", "qg", 0.25, perfect, 0, 0, 0), 2) == 45.28
    assert round(score(per_output, "immu4989", "qg", 0.25, perfect, 0, 0, 0), 2) == 42.36
    assert round(score(per_output, "defiaudit", "qa", None, {}, 0, 0, 0), 2) == 24.58     # attempt_1 only
    assert round(score(per_output, "defiaudit", "qa", None, {}, 1.0, 0, 0), 2) == 29.86   # Qwen never answers
    assert round(score(per_output, "immu4989", "ag", 0.25, perfect, 0, 0, 0), 2) == 42.78  # agreement adds 0.42


@needs_data
def test_time_fit_uses_the_gated_share():
    assert round(analyze_e2b.gate_fraction(per_output, 0.25), 3) == 0.575
    assert analyze_e2b.qwen_fraction(per_output, "ag", 0.25) == 1.0                       # agreement needs Qwen everywhere
    rows = {(r["scenario"], r["rule"], r["nvarc"][:13], r["rollouts"]): r["max_thinking_tokens"]
            for r in analyze_e2b.plan_table(per_output)}
    assert rows[("fp8_mtp (E1, 16 running)", "qa", "8 of 16 views", 1)] == 14097
    assert rows[("fp8_mtp (E1, 16 running)", "qg<0.25", "8 of 16 views", 1)] == 25257
    assert rows[("fp8_mtp (E1, 16 running)", "qa", "full NVARC", 1)] == 0                # no room next to full NVARC


def synthetic_results(tmp_path, correct_strata, name, tok_s=2000.0, infra=0):
    """One xhigh record per design output: natural answer after 10k reasoning tokens, forced answer at 8k."""
    challenges = json.load(open(os.path.join(DATA, "arc-agi_evaluation_challenges.json")))
    solutions = json.load(open(os.path.join(DATA, "arc-agi_evaluation_solutions.json")))
    requests, failed = [], []
    for stratum, tasks in DESIGN["design"].items():
        for task in tasks:
            for index in range(len(challenges[task]["test"])):
                good = stratum in correct_strata
                grid = solutions[task][index] if good else [[0, 0], [0, 0]]
                record = {"stratum": stratum, "task": task, "test_index": index, "effort": "xhigh", "attempt": 0,
                          "finish_reason": "stop", "natural_parsed": True, "natural_correct": good,
                          "natural_grid": grid, "reasoning_tokens": 10000, "completion_tokens": 11000,
                          "forced": {"8192": {"parsed": True, "correct": good, "grid": grid, "answer_tokens": 500}}}
                if len(failed) < infra:
                    record = {"stratum": stratum, "task": task, "test_index": index, "effort": "xhigh",
                              "attempt": 0, "error": "HTTPError 500", "infra": "http_500", "forced": {}}
                    failed.append(f"{task}_{index}")
                requests.append(record)
    summary = {"budgets": [8192, 16384, 24576, 32768, 49152],
               "throughput": {"median_tok_s_with_8plus_running": tok_s},
               "failure_classes": {"infra": failed, "not_run": [], "no_grid": []}}
    path = tmp_path / name
    path.write_text(json.dumps({"requests": requests, "summary": summary}))
    return str(path)


@needs_data
def test_go_hybrid_when_qwen_reproduces_and_fits(tmp_path):
    path = synthetic_results(tmp_path, {"qwen_only", "both"}, "go.json")
    report = analyze_e2b.analyze([path], DESIGN, per_output)
    assert report["verdict"] == "GO-hybrid"
    selected = report["selected"]
    assert selected["reproduced"] == 12 and min(selected["net_point"]) >= analyze_e2b.NET_GAIN_PTS
    exact = report["budgets"][16384]["policies"]["pass1"]["exact"]["defiaudit"]
    assert round(exact["nvarc"]["unweighted"], 2) == 43.75 and round(exact["nvarc"]["weighted"], 2) == 32.66
    assert exact["qa"]["unweighted"] > exact["nvarc"]["unweighted"] and exact["qa"]["task_losses"] >= 1
    assert report["budgets"][16384]["fits"]["qg<0.25"]["qwen_task_share"] < 1.0


@needs_data
def test_no_go_when_qwen_reproduces_nothing(tmp_path):
    report = analyze_e2b.analyze([synthetic_results(tmp_path, set(), "nogo.json")], DESIGN, per_output)
    assert report["verdict"] == "NO-GO" and report["selected"] is None
    model = report["budgets"][16384]["policies"]["pass1"]["model"]["defiaudit"]["qa"]["point"]
    assert model < report["nvarc_120"]["defiaudit"]                                  # displacement costs points


@needs_data
def test_infrastructure_failures_block_a_go(tmp_path):
    path = synthetic_results(tmp_path, {"qwen_only", "both"}, "infra.json", infra=3)
    report = analyze_e2b.analyze([path], DESIGN, per_output)
    assert report["infra_failures"] == 3 and report["verdict"] != "GO-hybrid"
    assert len(report["missing_outputs"]) == 3


@needs_data
def test_too_slow_to_fit(tmp_path):
    report = analyze_e2b.analyze([synthetic_results(tmp_path, {"qwen_only", "both"}, "slow.json", tok_s=50.0)],
                                 DESIGN, per_output)
    assert report["verdict"] == "NO-GO" and not report["candidates"]


@needs_data
def test_wave1_alone_is_partial(tmp_path):
    path = synthetic_results(tmp_path, {"qwen_only"}, "wave1.json")
    data = json.load(open(path))
    data["requests"] = [r for r in data["requests"] if r["stratum"] == "qwen_only"]
    open(path, "w").write(json.dumps(data))
    report = analyze_e2b.analyze([path], DESIGN, per_output)
    assert report["verdict"] == "PARTIAL"
    assert report["coverage"] == {"qwen_only": 18, "both": 0, "nvarc_only": 0, "neither": 0}
    assert report["budgets"][16384]["qwen_only_reproduced"] == 12


@needs_data
def test_tighter_gates_are_evaluated(tmp_path):
    assert analyze_e2b.TAUS[:2] == (0.15, 0.2)
    report = analyze_e2b.analyze([synthetic_results(tmp_path, {"qwen_only", "both"}, "go.json")], DESIGN, per_output)
    fits = report["budgets"][16384]["fits"]
    assert {"qg<0.15", "qg<0.2", "ag<0.15"} <= set(fits)
    assert fits["qg<0.15"]["qwen_task_share"] < fits["qg<0.2"]["qwen_task_share"] < fits["qg<0.25"]["qwen_task_share"]
