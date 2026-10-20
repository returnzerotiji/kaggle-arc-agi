"""Tests for E2b plan v2 (K2, K3, K7, K8, K10-K13 and the Wave-1 canary) against mock servers. No GPU needed."""
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
import mock_openai_server  # noqa: E402
from test_e2b_harness import KERNEL, ROOT, SCRIPT, load_module, write_tasks  # noqa: E402

CANARY_KERNEL = os.path.join(ROOT, "kernels", "e2b-qwen-canary", "e2b_qwen_canary.py")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import make_e2b_canary  # noqa: E402


def write_design(tmp_path, design):
    path = tmp_path / "design.json"
    path.write_text(json.dumps({"design": design}))
    return path


def single_task_env(tmp_path, url, design, **extra):
    challenge_file, _ = write_tasks(tmp_path)
    env = dict(E2B_OUT_DIR=tmp_path / "out", E2B_SERVER=url, E2B_DATA_FILE=challenge_file,
               E2B_DESIGN_JSON=write_design(tmp_path, design), E2B_BUDGETS="4,8,16", E2B_GLOBAL_MINUTES=5,
               E2B_FINISH_RESERVE_SECONDS=5, E2B_METRICS_SECONDS=0.1, E2B_CONCURRENCY=1, E2B_RETRY_MIN_TOKENS=1)
    env.update(extra)
    return env


def run_kernel(monkeypatch, env):
    kernel = load_module(KERNEL, monkeypatch, **env)
    kernel.main()
    kernel.save()
    return kernel, json.load(open(os.path.join(str(env["E2B_OUT_DIR"]), "e2b_results.json")))


def test_wave2_defaults_run_exactly_the_33_unmeasured_outputs(monkeypatch, tmp_path):
    kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path)            # full mode = Wave 2, no overrides
    assert kernel.CONCURRENCY == 30 and round((kernel.GLOBAL_DEADLINE - kernel.START) / 60) == 150
    assert kernel.MAX_MODEL_LEN == 81920 and kernel.SERVER_CONFIG == "fp8_mtp" and kernel.ANSWER_TOKENS == 3072
    assert len(kernel.SKIP_OUTPUTS) == 18
    assert {key.rsplit("_", 1)[0] for key in kernel.SKIP_OUTPUTS} == set(kernel.DESIGN["qwen_only"])
    canary = load_module(CANARY_KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path)     # Wave 1's settings are unchanged
    assert canary.CONCURRENCY == 20 and round((canary.GLOBAL_DEADLINE - canary.START) / 60) == 70
    assert not canary.SKIP_OUTPUTS and canary.MAX_MODEL_LEN == 65536
    wave1 = os.path.join(ROOT, "reference", "e2b-wave1", "e2b_results.json")
    if os.path.exists(wave1):
        measured = {f"{r['task']}_{r['test_index']}" for r in json.load(open(wave1))["requests"]}
        assert kernel.SKIP_OUTPUTS == measured
    data = os.path.join(ROOT, "data", "arc-prize-2026", "arc-agi_evaluation_challenges.json")
    if os.path.exists(data):
        challenges = json.load(open(data))
        solutions = json.load(open(data.replace("challenges", "solutions")))
        jobs = kernel.build_jobs(challenges, solutions, skip=kernel.SKIP_OUTPUTS)
        assert {s: sum(job[0] == s for job in jobs) for s in kernel.STRATUM_ORDER} == {
            "qwen_only": 0, "both": 8, "nvarc_only": 10, "neither": 15}


def test_canary_kernel_is_the_main_kernel_in_canary_mode():
    main = open(KERNEL, encoding="utf-8").read()
    assert open(CANARY_KERNEL, encoding="utf-8").read() == make_e2b_canary.canary_source(main)
    metadata = {name: json.load(open(os.path.join(ROOT, "kernels", name, "kernel-metadata.json")))
                for name in ("e2b-qwen-budget-curve", "e2b-qwen-canary")}
    for key in ("dataset_sources", "model_sources", "docker_image", "machine_shape", "enable_internet", "is_private"):
        assert metadata["e2b-qwen-budget-curve"][key] == metadata["e2b-qwen-canary"][key]


def test_parse_answer_rejects_echoes(monkeypatch, tmp_path):
    kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path)
    task = {"train": [{"input": [[1, 1]], "output": [[2]]}, {"input": [[3]], "output": [[4, 4]]}],
            "test": [{"input": [[5, 5]]}]}
    assert kernel.parse_answer("answer [[7]] - the input was [[5, 5]]", task, 0)[0] == [[7]]
    assert kernel.parse_grid("answer [[7]] - the input was [[5, 5]]") == [[5, 5]]       # E1's parser took the echo
    grid, info = kernel.parse_answer("[[2]] then [[1, 1]]", task, 0)                       # train output, train input
    assert grid == [[2]] and info == {"echoes_skipped": 2, "kind": "train_output"}
    assert kernel.parse_answer("only the input [[5, 5]]", task, 0) == (None, {"echoes_skipped": 1, "kind": None})


def test_reasoning_ids_drop_end_of_sequence_inside_thinking(monkeypatch, tmp_path):
    server, state, url = mock_openai_server.start({})
    try:
        kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path, E2B_SERVER=url)
        forcing = kernel.probe_forcing()
        eos = state.tokenize("<|im_end|>")
        assert forcing["mode"] == "token_ids" and forcing["eos_ids"][0] == eos[0]
        generated = state.tokenize("<think>") + state.tokenize("a b [[3]]") + eos
        work = {"prompt": "p", "reasoning_text": "a b [[3]]", "content": "", "prompt_token_ids": [1],
                "token_ids": generated}
        assert kernel.reasoning_ids(work, forcing) == (generated[:-1], "token_ids")
    finally:
        server.shutdown()


def test_capacity_is_read_from_the_vllm_log(monkeypatch, tmp_path):
    kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path)
    facts = kernel.capacity_from_log(os.path.join(ROOT, "reference", "e1", "vllm_server_0.log"))
    assert facts["kv_cache_tokens"] == 361600 and facts["max_concurrency"] == 17.08 and facts["block_size"] == 1600
    assert facts["kv_memory_gib"] == 11.75 and facts["model_memory_gib"] == 7.15 and facts["padding_layers"] == 3
    assert facts["mamba_cache_mode"] == "align" and facts["attention_backend"] == "FLASHINFER"
    assert facts["linear_kernel"] == "CutlassFP8ScaledMMLinearKernel"


def test_one_failed_budget_does_not_stop_the_others(monkeypatch, tmp_path):
    failed = []

    def fail_first_forced(request, ids):
        if request.get("stop") and not failed:
            failed.append(len(ids))
            return True
        return False

    server, state, url = mock_openai_server.start(SCRIPT, fail_completion=fail_first_forced)
    try:
        _, results = run_kernel(monkeypatch, single_task_env(tmp_path, url, {"qwen_only": ["aaaa0001"]}))
    finally:
        server.shutdown()
    record = results["requests"][0]
    assert record["forced"]["4"]["infra"] == "http_500" and record["forced"]["8"]["correct"] is True
    assert "error" not in record and results["summary"]["failure_classes"]["forced_infra"] == ["aaaa0001_0@4"]
    assert results["summary"]["failures"] == []


RETRY_SCRIPT = {
    "[[1, 1]]": {"attempts": [{"reasoning": ["thinking", "without", "an", "answer"], "finish_reason": "stop",
                               "no_think_end": True},
                              {"reasoning": ["w0", "GRID=[[7]]"], "content": "[[7]]", "finish_reason": "stop"}]},
    "[[2, 2]]": {"reasoning": ["v0", "v1"], "content": "[[5]]", "finish_reason": "stop"},
}


def test_early_stop_without_grid_gets_one_retry_in_the_tail(monkeypatch, tmp_path):
    server, state, url = mock_openai_server.start(RETRY_SCRIPT, delay=0.2)
    try:
        _, results = run_kernel(monkeypatch, single_task_env(
            tmp_path, url, {"qwen_only": ["aaaa0001"], "both": ["aaaa0002"]}))
    finally:
        server.shutdown()
    rows = {(r["task"], r["attempt"]): r for r in results["requests"]}
    first, retry, other = rows[("aaaa0001", 0)], rows[("aaaa0001", 1)], rows[("aaaa0002", 0)]
    assert first["retry_scheduled"] and not first["natural_parsed"] and first["answer_location"] == "none"
    assert retry["natural_correct"] is True and retry["t_start"] >= other["t_start"]     # only after the main queue
    assert results["summary"]["retries"] == {"scheduled": 1, "run": 1, "with_grid": 1}
    assert results["summary"]["tasks_solved_by_stratum_and_budget"]["qwen_only"]["natural"] == 0   # pass@1 unchanged


def test_dead_server_gets_no_more_requests(monkeypatch, tmp_path):
    server, state, url = mock_openai_server.start(SCRIPT)
    try:
        kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path, E2B_SERVER=url)
        kernel.SERVER_DEAD.set()
        task = {"train": [{"input": [[0]], "output": [[0]]}], "test": [{"input": [[1, 1]]}]}
        record, retries = kernel.run_output(("qwen_only", "aaaa0001", 0, task, [[7]]), {"mode": "token_ids"})
        assert record["infra"] == "server_dead" and retries == [] and not state.chat_requests
        assert kernel.failure_classes([record])["infra"] == ["aaaa0001_0"]
    finally:
        server.shutdown()


def test_calibration_separates_a_fair_sampler_from_a_greedy_one(monkeypatch, tmp_path):
    kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path)
    n = 3000
    probs, ids = [0.5, 0.3, 0.1, 0.06, 0.04], [10, 11, 12, 13, 14]
    top = [(token, math.log(p)) for token, p in zip(ids, probs)]
    rng = random.Random(0)
    nucleus = [p / 0.96 for p in probs[:4]]                     # top_p 0.95 keeps the first four tokens

    def scored(tokens):
        return {"top": [top] * len(tokens), "actual": tokens}

    fair = kernel.calibration(scored([rng.choices(ids[:4], nucleus)[0] for _ in range(n)]))
    greedy = kernel.calibration(scored([10] * n))
    outside = kernel.calibration(scored([14] * 50 + [10] * (n - 50)))
    assert abs(fair["z"]) < 3 and fair["out_of_support"] == 0
    assert greedy["z"] > 10 and outside["out_of_support"] > 0.01
    assert kernel.probe_positions(100, 5000, 1600) == [1601, 1602, 1603, 1604, 3201, 3202, 3203, 3204,
                                                       4801, 4802, 4803, 4804, 4999]


def test_verdict_attributes_fp8_and_mtp(monkeypatch, tmp_path):
    kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path)
    forcing = {"mode": "token_ids", "eos_ids": [1]}
    canary = {"phase_a": {"config": "fp8_mtp", "capabilities": {"logprobs_token_ids": True}, "block_size": 1600,
                          "stress": {"errors": [], "server_alive": True, "preemptions": 0, "peak_kv_usage": 0.8},
                          "decode": {"tok_s_per_request": 25.0},
                          "prefix": {"warm_cold_identical_leading_tokens": 64, "warm_cold_compared": 64}},
              "phase_b": {"capacity": {"max_concurrency": 9.6}}, "records": [],
              "comparison": {"t1": {"top1_disagreement": 0.05}, "t2": {"top1_disagreement": 0.04},
                             "floor": {"top1_disagreement": 0.002}},
              "calibration": {"t1": {"z": 1.2, "out_of_support": 0.001}}, "stop_positions": {}}
    verdict = kernel.verdict(canary, forcing)
    assert (verdict["startup"], verdict["probes"], verdict["kv_stress"], verdict["speed"]) == ("PASS",) * 4
    assert verdict["fp8_kv_implicated"] is True and verdict["mtp_implicated"] is False
    assert verdict["recommended_server_config"] == "bf16_mtp" and verdict["bf16_capacity"] == {"max_concurrency": 9.6}
    # an end-of-sequence sampled where the target model gave it < 0.1 %: MTP implicated, FP8 not
    canary["comparison"] = {"t1": {"top1_disagreement": 0.004}, "floor": {"top1_disagreement": 0.003}}
    canary["stop_positions"] = {f"s{i}": {"a": {"logp_eos": math.log(1e-5), "logp_think_end": None}}
                                for i in range(3)}
    verdict = kernel.verdict(canary, forcing)
    assert verdict["fp8_kv_implicated"] is False and verdict["mtp_implicated"] is True
    assert verdict["recommended_server_config"] == "fp8"
    # where FP8 stopped, BF16 prefers '</think>': FP8 implicated through the stop positions
    canary["stop_positions"] = {f"s{i}": {"a": {"logp_eos": -0.1, "logp_think_end": -2.5},
                                          "b": {"logp_eos": -2.0, "logp_think_end": -0.3}} for i in range(3)}
    verdict = kernel.verdict(canary, forcing)
    assert verdict["fp8_kv_implicated"] is True and verdict["mtp_implicated"] is False
    # slow decoding and preemptions
    canary["phase_a"]["decode"] = {"tok_s_per_request": 12.0}
    canary["phase_a"]["stress"]["preemptions"] = 3
    verdict = kernel.verdict(canary, forcing)
    assert verdict["speed"] == "FAIL" and verdict["kv_stress"] == "REDUCE-CONCURRENCY"
    assert verdict["wave2_concurrency"] == 16


CANARY_SCRIPT = {
    "[[1, 1]]": {"reasoning": ["w0", "GRID=[[7]]", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9"],
                 "content": "[[7]]", "finish_reason": "stop"},
    "[[2, 2]]": {"reasoning": [f"w{i}" if i != 9 else "GRID=[[5]]" for i in range(20)], "finish_reason": "length"},
    "[[3, 3]]": {"reasoning": ["a", "b", "c"], "content": "[[8]]", "finish_reason": "stop"},
    "[[4, 4]]": {"reasoning": ["r0", "GRID=[[1]]", "r2"], "finish_reason": "stop", "no_think_end": True},
    "[[6, 6]]": {"reasoning": ["q0", "q1"], "content": "[[2]]", "finish_reason": "stop"},
}


def test_canary_end_to_end_against_two_mock_servers(monkeypatch, tmp_path):
    def task(*test_inputs):
        return {"train": [{"input": [[0]], "output": [[0]]}], "test": [{"input": grid} for grid in test_inputs]}
    challenges = {"cccc0001": task([[1, 1]]), "cccc0002": task([[2, 2]], [[3, 3]]), "llll0001": task([[4, 4]]),
                  "llll0002": task([[6, 6]])}
    solutions = {"cccc0001": [[[7]]], "cccc0002": [[[5]], [[8]]], "llll0001": [[[1]]], "llll0002": [[[2]]]}
    (tmp_path / "eval_challenges.json").write_text(json.dumps(challenges))
    (tmp_path / "eval_solutions.json").write_text(json.dumps(solutions))
    server_a, state_a, url_a = mock_openai_server.start(CANARY_SCRIPT, numerics="fp8", delay=0.1)
    server_b, state_b, url_b = mock_openai_server.start(CANARY_SCRIPT, numerics="bf16", delay=0.1,
                                                        tokenizer_of=state_a)
    gates = {f"E2B_GATE_{name}": 0 for name in ("STRESS", "PHASE_B", "BF16_STRESS", "RESAMPLE", "SCORING")}
    extras = {f"E2B_CANARY_{name}": 1 for name in ("STRESS", "LOW_RERUN", "PHASE_B", "MTP_CHECK")}
    try:
        _, results = run_kernel(monkeypatch, dict(
            **extras, E2B_MODE="canary", E2B_OUT_DIR=tmp_path / "out", E2B_SERVER=url_a, E2B_SERVER_B=url_b,
            E2B_DATA_FILE=tmp_path / "eval_challenges.json", E2B_BUDGETS="4,8,16", E2B_GLOBAL_MINUTES=10,
            E2B_FINISH_RESERVE_SECONDS=5, E2B_METRICS_SECONDS=0.1, E2B_CONCURRENCY=4, E2B_STRESS_CONTEXT=48,
            E2B_STRESS_DECODE=4, E2B_SCORED_TRACES=4, E2B_RETRY_MIN_TOKENS=1,
            E2B_CANARY_TASKS=json.dumps(["cccc0001", "cccc0002"]),
            E2B_E1_EMPTY_LOW=json.dumps(["llll0001_0", "llll0002_0"]), **gates))
    finally:
        server_a.shutdown()
        server_b.shutdown()
    canary = results["canary"]
    a = canary["phase_a"]
    assert a["capabilities"] == {"prompt_logprobs": True, "cache_salt": True, "ignore_eos": True, "seed": True,
                                 "logprobs_token_ids": True,
                                 "return_token_ids": True}
    assert a["stress"]["requests"] == 4 and a["stress"]["errors"] == [] and a["decode"]["errors"] == []
    assert a["prefix"]["warm_cold_identical_leading_tokens"] == a["prefix"]["warm_cold_compared"] > 0
    assert canary["low_empty_phase_a"] == ["llll0001_0"]
    assert "llll0001_0_low" in canary["scored"] and set(canary["scored"]) <= set(canary["comparison"])
    assert canary["comparison"]["floor"]["top1_disagreement"] == 0
    assert canary["comparison"]["llll0001_0_low"]["mean_abs_delta_top1_logprob"] > 0      # fp8 vs bf16 mock numerics
    assert set(canary["stop_positions"]["llll0001_0_low"]) == {"a", "b"}
    assert canary["low_empty_phase_b"] == ["llll0001_0"] and canary["low_rerun_count_phase_b"] == 1
    assert canary["phase_b"]["config"] == "bf16_mtp" and canary["phase_b"]["stress"]["requests"] == 2
    verdict = canary["verdict"]
    assert verdict["startup"] == "PASS" and verdict["probes"] == "PASS" and verdict["kv_stress"] == "PASS"
    assert verdict["fp8_kv_implicated"] is False and verdict["real_outputs"] == "PASS"
    rows = {(r["task"], r["test_index"], r["effort"], r.get("phase")): r for r in results["requests"]}
    low = rows[("llll0001", 0, "low", "A")]
    assert low["answer_location"] == "reasoning_only" and low["forced"][str(low["reasoning_tokens"])]["correct"]
    assert all("cached_tokens" in f and f["think_end_count"] == 1 for r in canary["records"]
               if r["effort"] == "xhigh" for f in r["forced"].values())
    assert results["summary"]["outputs"] == 3
    assert all(r["server_config"] == "bf16_mtp" for r in results["requests"] if r.get("phase") == "B")


# ---------------- plan v3: harness prompt, stop ids, answer cap, rescue, context clamp, lean Wave 1 ----------------

# github.com/arcprize/arc-agi-benchmarking (MIT): src/arc_agi_benchmarking/prompts/system_prompt.txt, verbatim
HARNESS_SYSTEM_PROMPT = (
    "You are participating in a puzzle solving competition. You are an expert at solving puzzles.\n\n"
    "Below is a list of input and output pairs with a pattern. Your goal is to identify the pattern or transformation "
    "in the training examples that maps the input to the output, then apply that pattern to the test input to give a "
    "final output.\n\nRespond in the format of the training output examples\n\n--Training Examples--\n"
    "{training_examples}\n--End of Training Examples--\n\n--Test Input--\n{test_input}\n--End of Test Input--\n\n"
    "Your response:")


def harness_prompt(task, index):
    """prompt_manager.convert_task_pairs_to_prompt, re-implemented."""
    examples = ""
    for i, pair in enumerate(task["train"]):
        examples += f"--Example {i}-- \n\n INPUT: \n\n" + json.dumps(pair["input"]) + "\n\n"
        examples += "OUTPUT: \n\n" + json.dumps(pair["output"]) + "\n\n"
    return HARNESS_SYSTEM_PROMPT.format(training_examples=examples, test_input=json.dumps(task["test"][index]["input"]))


def test_prompt_is_byte_identical_to_the_arc_prize_harness(monkeypatch, tmp_path):
    kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path)
    task = {"train": [{"input": [[1, 2]], "output": [[3]]}, {"input": [[0]], "output": [[9, 9]]}],
            "test": [{"input": [[4, 5]]}, {"input": [[6]]}]}
    assert kernel.build_prompt(task, 1) == harness_prompt(task, 1)
    data = os.path.join(ROOT, "data", "arc-prize-2026", "arc-agi_evaluation_challenges.json")
    if os.path.exists(data):
        challenges = json.load(open(data))
        keys = [(t, i) for tasks in kernel.DESIGN.values() for t in tasks for i in range(len(challenges[t]["test"]))]
        assert len(keys) == 51
        assert all(kernel.build_prompt(challenges[t], i) == harness_prompt(challenges[t], i) for t, i in keys)


RESCUE_SCRIPT = {"[[1, 1]]": {"reasoning": ["r0", "r1", "r2", "GRID=[[7]]"], "finish_reason": "stop",
                              "no_think_end": True}}


def test_full_reasoning_rescue_counts_at_every_larger_budget(monkeypatch, tmp_path):
    server, state, url = mock_openai_server.start(RESCUE_SCRIPT)
    try:
        kernel, results = run_kernel(monkeypatch, single_task_env(tmp_path, url, {"qwen_only": ["aaaa0001"]}))
    finally:
        server.shutdown()
    record = results["requests"][0]
    length = record["reasoning_tokens"]                         # <think> r0 r1 r2 GRID (end-of-sequence dropped)
    assert record["natural_parsed"] is False and record["forced"][str(length)]["correct"] is True
    assert record["last_ids"][-1] in results["forcing"]["eos_ids"] and length == 5
    assert kernel.answer_at(record, 4) is False and all(kernel.answer_at(record, b) is True for b in (5, 8, 16))
    assert results["summary"]["tasks_solved_by_stratum_and_budget"]["qwen_only"] == {
        "tasks": 1, "4": 0, "8": 1, "16": 1, "natural": 0}
    assert not record.get("retry_scheduled")                    # the rescue is a usable grid: no retry


def test_natural_request_never_exceeds_the_context(monkeypatch, tmp_path):
    server, state, url = mock_openai_server.start(SCRIPT)
    try:
        run_kernel(monkeypatch, single_task_env(tmp_path, url, {"qwen_only": ["aaaa0001"]}, E2B_MAX_MODEL_LEN=300))
    finally:
        server.shutdown()
    natural = [r for r in state.chat_requests if r["max_tokens"] != 64]          # skip the start-up probe
    prompt = state.tokenize(state.template(natural[0]["messages"]))
    assert natural[0]["max_tokens"] == 300 - len(prompt) - 64


def test_lean_wave1_runs_one_batch_with_its_defaults(monkeypatch, tmp_path):
    for mode, minutes, context in (("canary", 70, 65536), ("full", 150, 81920)):
        kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path, E2B_MODE=mode)
        assert round((kernel.GLOBAL_DEADLINE - kernel.START) / 60) == minutes and kernel.MAX_MODEL_LEN == context
        assert kernel.ANSWER_TOKENS == 3072 and not kernel.CANARY_LADDER
        assert kernel.CANARY_EXTRAS == {"stress": False, "low_rerun": False, "phase_b": False, "mtp_check": True}
    assert kernel.CANARY_TASKS == kernel.DESIGN["qwen_only"]
    server, state, url = mock_openai_server.start(SCRIPT, delay=0.3)
    try:
        env = single_task_env(tmp_path, url, {"qwen_only": ["aaaa0001", "aaaa0002", "aaaa0004"]},
                              E2B_MODE="canary", E2B_GLOBAL_MINUTES=5)
        _, results = run_kernel(monkeypatch, env)
    finally:
        server.shutdown()
    canary = results["canary"]
    assert "stress" not in canary["phase_a"] and "phase_b" not in canary
    assert 1 <= len(canary["scored"]) <= 3 and set(canary["calibration"]) == set(canary["scored"])   # MTP check on
    assert "aaaa0001_0_xhigh" in canary["think_end_emission"]           # probed where '</think>' was emitted
    assert canary["think_end_emission"]["aaaa0001_0_xhigh"]["rank"] is not None
    assert canary["verdict"]["abort"] is None
    assert all(r["effort"] == "xhigh" for r in canary["records"]) and len(canary["records"]) == 4
    starts = [r["t_start"] for r in canary["records"]]
    assert max(starts) - min(starts) < 0.25                                       # one batch: all start together
    assert canary["batch"]["requests"] == 4 and canary["batch"]["preemptions"] == 0
    assert canary["phase_a"]["prefix"]["prefixes"][0]["hit_share"] == 1.0
    verdict = canary["verdict"]
    assert verdict["prefix_cache"] == "PASS" and verdict["kv_stress"] == "PASS" and verdict["speed"] == "PASS"
    assert verdict["fp8_kv_implicated"] is None                       # no BF16 phase: FP8 not tested
    assert verdict["mtp_implicated"] in (True, False)                 # computed (mock tokens are not real samples)
    assert not [r for r in state.chat_requests if (r.get("chat_template_kwargs") or {}).get("reasoning_effort") == "low"
                and r["max_tokens"] != 64]                                        # no E1 low-effort re-runs


def test_wave1_tries_only_fp8_mtp(monkeypatch, tmp_path):
    kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path, E2B_MODE="canary")
    tried = []

    def fake_start(model_dir, extra_args, attempt_number, optional=1):
        tried.append(extra_args)
        log_path = tmp_path / f"vllm_server_{attempt_number}.log"
        log_path.write_text("EngineCore failed")
        return None, str(log_path)

    monkeypatch.setattr(kernel, "start_server", fake_start)
    assert kernel.start_with_ladder("model", "fp8_mtp", "A", reserve_minutes=60) is None
    assert tried == [kernel.SERVER_CONFIGS["fp8_mtp"]]
    full = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path)
    tried.clear()
    monkeypatch.setattr(full, "start_server", fake_start)
    full.start_with_ladder("model", "fp8_mtp", "main", reserve_minutes=0)
    assert tried == full.SERVER_OPTION_LADDER                                  # Wave 2 keeps E1's ladder


def test_abort_rules_stop_the_run(monkeypatch, tmp_path):
    kernel = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path)
    state = {}
    rows = [{"generation_tokens_total": 10, "num_requests_running": 3},
            {"generation_tokens_total": 10, "num_requests_running": 3}]
    assert not kernel.stall_check(rows[0], state, 0) and not kernel.stall_check(rows[1], state, 200)
    assert kernel.stall_check(rows[1], state, 301)                                  # 5 min without a token
    assert not kernel.stall_check({"generation_tokens_total": 10, "num_requests_running": 0}, {}, 999)
    for _ in range(9):                                                               # cap failures need >= 10 answers
        kernel.check_forced({"finish_reason": "length", "think_end_count": 1}, "x@8192")
    assert kernel.ABORT["reason"] is None
    kernel.check_forced({"finish_reason": "length", "think_end_count": 1}, "x@8192")
    assert "3072-token cap" in kernel.ABORT["reason"] and kernel.SERVER_DEAD.is_set()
    task = {"train": [{"input": [[0]], "output": [[0]]}], "test": [{"input": [[1, 1]]}]}
    record, _ = kernel.run_output(("qwen_only", "aaaa0001", 0, task, [[7]]), {"mode": "token_ids"})
    assert record["infra"] == "aborted" and kernel.results["abort"]["reason"] == kernel.ABORT["reason"]
    leak = load_module(KERNEL, monkeypatch, E2B_OUT_DIR=tmp_path)
    leak.check_forced({"finish_reason": "stop", "think_end_count": 2}, "y@16384")
    assert leak.ABORT["reason"].startswith("leak: the forced prefix of y@16384")
