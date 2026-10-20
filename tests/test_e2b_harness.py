"""Tests for the E2b kernel (kernels/e2b-qwen-budget-curve) against a mock OpenAI-compatible server. No GPU needed."""
import importlib.util
import json
import os
import sys
import uuid

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
KERNEL = os.path.join(ROOT, "kernels", "e2b-qwen-budget-curve", "e2b_qwen_budget_curve.py")
E1_KERNEL = os.path.join(ROOT, "kernels", "e1-qwen-throughput", "e1_qwen_throughput.py")
sys.path.insert(0, os.path.dirname(__file__))
import mock_openai_server  # noqa: E402


def load_module(path, monkeypatch, **env):
    for key in [k for k in os.environ if k.startswith("E2B_")]:
        monkeypatch.delenv(key)
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    spec = importlib.util.spec_from_file_location(f"module_{uuid.uuid4().hex}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_design_matches_preregistration(monkeypatch, tmp_path):
    kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path)
    registered = json.load(open(os.path.join(ROOT, "analysis", "2026-10-18", "e2b_design.json")))["design"]
    assert kernel.DESIGN == registered
    assert sum(len(tasks) for tasks in kernel.DESIGN.values()) == 32


def test_infrastructure_and_prompt_identical_to_e1(monkeypatch, tmp_path):
    kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path)
    e1 = load_module(E1_KERNEL, monkeypatch)
    assert kernel.REFERENCE_HASHES == e1.REFERENCE_HASHES and len(kernel.REFERENCE_HASHES) == 81
    assert kernel.VERIFIED_EXTRA_WHEELS == e1.VERIFIED_EXTRA_WHEELS
    assert kernel.SERVER_OPTION_LADDER == e1.SERVER_OPTION_LADDER
    task = {"train": [{"input": [[1, 2]], "output": [[3]]}], "test": [{"input": [[4, 5]]}, {"input": [[6]]}]}
    # the one deliberate change since E1: the harness's extra newline before "--End of Training Examples--"
    assert kernel.build_prompt(task, 1) == e1.build_prompt(task, 1).replace(
        "\n--End of Training Examples--", "\n\n--End of Training Examples--")
    assert kernel.SAMPLING == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}


def test_parse_grid_takes_last_valid_grid(monkeypatch, tmp_path):
    kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path)
    assert kernel.parse_grid("first [[1, 2], [3, 4]] then [[5]]") == [[5]]
    assert kernel.parse_grid("```\n[[1,2],\n [3,4]]\n```") == [[1, 2], [3, 4]]
    assert kernel.parse_grid("ragged [[1, 2], [3]] and bad [[10]]") is None
    assert kernel.parse_grid("") is None


def test_answer_at_uses_natural_answer_only_within_budget(monkeypatch, tmp_path):
    kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path)
    record = {"reasoning_tokens": 100, "natural_parsed": True, "natural_correct": True,
              "forced": {"50": {"correct": False, "parsed": True}}}
    assert kernel.answer_at(record, 100) is True
    assert kernel.answer_at(record, 50) is False
    assert kernel.answer_at(record, 20) is None
    truncated = {"reasoning_tokens": 80, "natural_parsed": False, "forced": {"80": {"correct": True, "parsed": True}}}
    assert kernel.answer_at(truncated, 96) is True


def write_tasks(tmp_path):
    def task(*test_inputs):
        return {"train": [{"input": [[0]], "output": [[0]]}], "test": [{"input": grid} for grid in test_inputs]}
    challenges = {"aaaa0001": task([[1, 1]]), "aaaa0002": task([[2, 2]]), "aaaa0003": task([[3, 3]]),
                  "aaaa0004": task([[4, 4]], [[6, 6]])}
    solutions = {"aaaa0001": [[[7]]], "aaaa0002": [[[5]]], "aaaa0003": [[[8]]], "aaaa0004": [[[1]], [[2]]]}
    challenge_file = tmp_path / "eval_challenges.json"
    challenge_file.write_text(json.dumps(challenges))
    (tmp_path / "eval_solutions.json").write_text(json.dumps(solutions))
    design_file = tmp_path / "design.json"
    design_file.write_text(json.dumps({"design": {"qwen_only": ["aaaa0001"], "both": ["aaaa0002"],
                                                  "nvarc_only": ["aaaa0003"], "neither": ["aaaa0004"]}}))
    return challenge_file, design_file


SCRIPT = {
    # natural answer after 10 reasoning words; a wrong grid early, the right one at word 6
    "[[1, 1]]": {"reasoning": ["w0", "w1", "GRID=[[9]]", "w3", "w4", "w5", "GRID=[[7]]", "w7", "w8", "w9"],
                 "content": "Final:\n[[7]]", "finish_reason": "stop"},
    # cut at the generation cap while still thinking; the right grid appears at word 12
    "[[2, 2]]": {"reasoning": [f"w{i}" if i != 12 else "GRID=[[5]]" for i in range(20)], "finish_reason": "length"},
    "[[3, 3]]": {"status": 500},
    "[[4, 4]]": {"reasoning": ["a", "b", "c"], "content": "[[1]]", "finish_reason": "stop"},
    "[[6, 6]]": {"reasoning": ["a", "b", "c"], "content": "[[3]]", "finish_reason": "stop"},
}


@pytest.mark.parametrize("supports_token_ids,template_opens_think,expected_mode",
                         [(True, False, "token_ids"), (False, True, "retokenize")])
def test_end_to_end_against_mock_server(monkeypatch, tmp_path, supports_token_ids, template_opens_think,
                                        expected_mode):
    server, state, url = mock_openai_server.start(SCRIPT, supports_token_ids=supports_token_ids,
                                                  template_opens_think=template_opens_think, delay=0.5)
    challenge_file, design_file = write_tasks(tmp_path)
    try:
        kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path / "out", E2B_SERVER=url,
                             E2B_DATA_FILE=challenge_file, E2B_DESIGN_JSON=design_file, E2B_BUDGETS="4,8,16",
                             E2B_GLOBAL_MINUTES=5, E2B_FINISH_RESERVE_SECONDS=5, E2B_METRICS_SECONDS=0.1,
                             E2B_CONCURRENCY=3)
        kernel.main()
        kernel.save()
    finally:
        server.shutdown()
    results = json.load(open(tmp_path / "out" / "e2b_results.json"))
    assert results["forcing"]["mode"] == expected_mode
    by_key = {f"{r['task']}_{r['test_index']}": r for r in results["requests"]}
    assert set(by_key) == {"aaaa0001_0", "aaaa0002_0", "aaaa0003_0", "aaaa0004_0", "aaaa0004_1"}

    first = by_key["aaaa0001_0"]
    assert first["natural_correct"] is True
    assert first["forced"]["4"]["correct"] is False and first["forced"]["4"]["parsed"] is True
    assert first["forced"]["8"]["correct"] is True
    assert "16" not in first["forced"]                       # reasoning shorter than 16: natural answer counts

    second = by_key["aaaa0002_0"]
    assert second["finish_reason"] == "length" and second["natural_parsed"] is False
    assert second["forced"]["8"]["parsed"] is False and second["forced"]["16"]["correct"] is True

    assert "error" in by_key["aaaa0003_0"]
    summary = results["summary"]["tasks_solved_by_stratum_and_budget"]
    assert summary["qwen_only"] == {"tasks": 1, "4": 0, "8": 1, "16": 1, "natural": 1}
    assert summary["both"] == {"tasks": 1, "4": 0, "8": 0, "16": 1, "natural": 0}
    assert summary["nvarc_only"]["16"] == 0 and summary["neither"]["16"] == 0     # one of two outputs wrong
    assert results["summary"]["failures"] == ["aaaa0003_0"]
    assert results["summary"]["throughput"]["overall_tok_s"] is not None

    # requests sent: token ids only when supported; forced answers are greedy and stop at the chat end tag
    assert all(bool(r.get("return_token_ids")) == supports_token_ids for r in state.chat_requests[1:])
    assert all(r["temperature"] == 0.0 and r["stop"] == ["<|im_end|>"] for r in state.completion_requests)
    eos = results["forcing"]["eos_ids"]
    assert eos == state.tokenize("<|im_end|>") + state.tokenize("<|endoftext|>")
    assert all(r["stop_token_ids"] == eos and r["max_tokens"] == 3072 for r in state.completion_requests)
    traces = [json.loads(line) for line in open(tmp_path / "out" / "e2b_traces.jsonl")]
    assert len(traces) == 5 and any(t.get("reasoning_text", "").startswith("w0 w1 GRID") for t in traces)


def test_reasoning_ids_never_include_the_final_answer(monkeypatch, tmp_path):
    server, state, url = mock_openai_server.start({})
    try:
        kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path, E2B_SERVER=url)
        end = state.tokenize("</think>")
        generated = state.tokenize("<think>") + state.tokenize("a b c") + end + state.tokenize("\n\n[[7]]")
        work = {"prompt": "p", "reasoning_text": "a b c", "content": "[[7]]", "prompt_token_ids": [1, 2],
                "token_ids": generated}
        forcing = {"mode": "token_ids", "think_end_ids": end, "retokenize_available": True}
        ids, how = kernel.reasoning_ids(work, forcing)
        assert how == "token_ids" and state.detokenize(ids) == "<think>a b c"
        # '</think>' is not one token: never slice generated ids, re-tokenise the reasoning text instead
        ids, how = kernel.reasoning_ids(work, dict(forcing, think_end_ids=end + end))
        assert how == "retokenize" and state.detokenize(ids) == "a b c"
        # one response without ids: fall back for that output only
        assert kernel.reasoning_ids(dict(work, token_ids=None), forcing)[1] == "retokenize"
        # answer present but end of thinking not found: re-tokenise rather than risk leaking the answer
        assert kernel.reasoning_ids(dict(work, token_ids=generated[:4]), forcing)[1] == "retokenize"
        # cut while still thinking (no answer yet): every generated id is reasoning
        cut = dict(work, content="", token_ids=state.tokenize("<think>") + state.tokenize("a b c d"))
        ids, how = kernel.reasoning_ids(cut, forcing)
        assert how == "token_ids" and len(ids) == 5
    finally:
        server.shutdown()


def test_probe_refuses_token_ids_when_think_end_is_split(monkeypatch, tmp_path):
    server, state, url = mock_openai_server.start({}, supports_token_ids=True, split_think_end=True)
    try:
        kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path, E2B_SERVER=url)
        forcing = kernel.probe_forcing()
        assert len(forcing["think_end_ids"]) == 2 and forcing["mode"] == "retokenize"
    finally:
        server.shutdown()


def test_throughput_uses_only_busy_intervals(monkeypatch, tmp_path):
    kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path)
    rows = [{"t": 0, "generation_tokens_total": 0, "num_requests_running": 16},
            {"t": 10, "generation_tokens_total": 4000, "num_requests_running": 16},
            {"t": 20, "generation_tokens_total": 5000, "num_requests_running": 2}]
    stats = kernel.throughput(rows)
    assert stats["median_tok_s_with_8plus_running"] == 400 and stats["overall_tok_s"] == 250
