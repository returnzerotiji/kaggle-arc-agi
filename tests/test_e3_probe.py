"""Tests for E3 (kernels/e3-repair-probe): the probe's logic against NVARC's real arc_loader.py with a mock model
(tests/mock_nvarc_backend.py), its fidelity to the submission notebook's NVARC code, the hardcoded targets, and full
runs of the kernel script with 2 spawned workers. No GPU, no torch."""
import ast
import importlib.util
import json
import os
import subprocess
import sys
import uuid

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PROBE = os.path.join(ROOT, "kernels", "e3-repair-probe", "e3_repair_probe.py")
NOTEBOOK = os.path.join(ROOT, "kernels", "e3-repair-probe", "e3-repair-probe.ipynb")
METADATA = os.path.join(ROOT, "kernels", "e3-repair-probe", "kernel-metadata.json")
BASELINE = os.path.join(ROOT, "kernels", "nvarc-baseline-2026", "nvarc-baseline-2026.ipynb")
BASELINE_METADATA = os.path.join(ROOT, "kernels", "nvarc-baseline-2026", "kernel-metadata.json")
MOCK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mock_nvarc_backend.py")
TARGETS = os.path.join(ROOT, "analysis", "2026-10-19", "e3_targets.json")
PLAN = os.path.join(ROOT, "notes", "e3_nvarc_repair_probe.md")
DATA = os.path.join(ROOT, "data", "arc-prize-2026")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import make_e3_notebook  # noqa: E402

# Synthetic tasks: non-square, many colours, so every rotation / transpose / colour permutation matters.
CHALLENGES = {
    "aaaa0001": {"train": [{"input": [[1, 2], [3, 4]], "output": [[4, 3], [2, 1]]},
                           {"input": [[5, 6, 7]], "output": [[7, 6, 5]]}],
                 "test": [{"input": [[1, 2, 3], [4, 5, 6], [0, 1, 2]]}]},
    "bbbb0002": {"train": [{"input": [[1]], "output": [[1, 1]]}], "test": [{"input": [[2, 3]]}]},
    "cccc0003": {"train": [{"input": [[0, 1], [1, 0]], "output": [[1, 0], [0, 1]]}], "test": [{"input": [[2, 2], [3, 3]]}]},
    "dddd0004": {"train": [{"input": [[4]], "output": [[4, 4, 4]]}], "test": [{"input": [[5]]}]},
}
SOLUTIONS = {
    "aaaa0001": [[[3, 1, 4, 1, 5], [9, 2, 6, 5, 3], [5, 8, 9, 7, 9]]],
    "bbbb0002": [[[1, 2], [3, 4], [5, 6], [7, 8]]],
    "cccc0003": [[[1, 2, 3, 4], [4, 5, 6, 7], [7, 8, 9, 0], [0, 1, 2, 3]]],
    "dddd0004": [[[0, 1, 2], [3, 4, 5], [6, 7, 8]]],
}
TEST_TARGETS = {"near_miss": {"aaaa0001_0": {"wrong_cells": [[0, 1, 7], [2, 4, 0]]},
                              "cccc0003_0": {"wrong_cells": [[1, 1, 8]]}},
                "controls": ["bbbb0002_0", "dddd0004_0"]}
# the "model" is unsure of nothing by default; it confidently believes 8 at a near-miss's wrong cell (cccc0003) and a
# wrong colour in a correct grid (dddd0004)
MOCK_CONFIG = {"cccc0003_0": {"prefers": [[1, 1, 8, 0.97]]}, "dddd0004_0": {"prefers": [[0, 0, 9, 0.97]]}}


def baseline_cell(filename):
    with open(BASELINE, encoding="utf-8") as handle:
        return make_e3_notebook.baseline_cell(json.load(handle), filename)


@pytest.fixture
def workspace(tmp_path):
    nvarc = tmp_path / "nvarc"
    data = tmp_path / "data"
    nvarc.mkdir()
    data.mkdir()
    (nvarc / "arc_loader.py").write_text(baseline_cell("arc_loader.py").split("\n", 1)[1], encoding="utf-8")
    (data / "arc-agi_evaluation_challenges.json").write_text(json.dumps(CHALLENGES))
    (data / "arc-agi_evaluation_solutions.json").write_text(json.dumps(SOLUTIONS))
    (tmp_path / "targets.json").write_text(json.dumps(TEST_TARGETS))
    return tmp_path


def load_probe(monkeypatch, workspace, **env):
    for key in [k for k in os.environ if k.startswith("E3_")]:
        monkeypatch.delenv(key)
    settings = {"E3_NVARC_DIR": workspace / "nvarc", "E3_DATA_DIR": workspace / "data",
                "E3_OUT_DIR": workspace / "out", "E3_MOCK_CONFIG": json.dumps(MOCK_CONFIG)}
    settings.update(env)
    for key, value in settings.items():
        monkeypatch.setenv(key, str(value))
    spec = importlib.util.spec_from_file_location(f"e3_{uuid.uuid4().hex}", PROBE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mock_backend(workspace):
    spec = importlib.util.spec_from_file_location(f"mock_{uuid.uuid4().hex}", MOCK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    backend = module.Backend(0, str(workspace / "nvarc"))
    backend.test_set = backend.ArcDataset(queries=CHALLENGES, is_orig=True)
    return backend


def scorer(probe, backend, key):
    multi = backend.test_set.change_keys([key.split("_")[0]]).split_multi_replies()
    max_len = backend.max_seq_length - backend.max_new_tokens

    def items_fn(grid):
        return probe.scoring_items(backend.ArcDataset, multi.queries[key], key, grid, backend.formatter, max_len,
                                   probe.augmentation_seed(key))
    return items_fn, (lambda grid: probe.score_grid(grid, items_fn, backend.forward, backend.ArcDataset.invert_mod))


# ---------------- logic ----------------

def test_reply_layout_and_cell_positions(monkeypatch, workspace):
    probe = load_probe(monkeypatch, workspace)
    assert probe.reply_layout([[1, 2, 3], [4, 5, 6]]) == [1, 2, 3, 10, 4, 5, 6, 15]
    assert probe.cell_positions((2, 3)).tolist() == [[0, 1, 2], [4, 5, 6]]
    with pytest.raises(ValueError):
        probe.apply_wrong_cells([[1, 2]], [[0, 0, 1]])
    assert probe.apply_wrong_cells([[1, 2]], [[0, 1, 7]]).tolist() == [[1, 7]]


def test_scoring_views_are_nvarcs_and_shared_by_all_candidates(monkeypatch, workspace):
    probe = load_probe(monkeypatch, workspace)
    backend = mock_backend(workspace)
    items_fn, _ = scorer(probe, backend, "aaaa0001_0")
    truth = np.array(SOLUTIONS["aaaa0001"][0])
    start = probe.apply_wrong_cells(truth, TEST_TARGETS["near_miss"]["aaaa0001_0"]["wrong_cells"])
    a, b = items_fn(truth), items_fn(start)
    assert len(a) == 8 and [x[:2] for x in a] == [x[:2] for x in b]          # same 8 views, same queries
    assert sum("transpose" in view for view, *_ in a) == 4 and all("permute" in view for view, *_ in a)
    for (view, _, reply, view_grid), grid in [(x, truth) for x in a] + [(x, start) for x in b]:
        assert np.array_equal(view_grid, backend.ArcDataset.forward_mod(grid, view))
        assert reply == backend.formatter.fmt_reply([view_grid])
    assert {view_grid.shape for *_, view_grid in a} == {(3, 5), (5, 3)}


def test_per_cell_beliefs_map_back_to_the_original_cells_in_every_view(monkeypatch, workspace):
    """The mock's beliefs are defined on the original grid and pushed into each view with NVARC's forward_mod; the
    probe's inverse must bring every belief back to its original cell and colour, view by view."""
    probe = load_probe(monkeypatch, workspace, E3_MOCK_CONFIG=json.dumps({"aaaa0001_0": {"weak": [[1, 3, 0.3]]}}))
    backend = mock_backend(workspace)
    items_fn, score = scorer(probe, backend, "aaaa0001_0")
    truth = np.array(SOLUTIONS["aaaa0001"][0])
    for (view, query, reply, view_grid), (ids, logp) in zip(items_fn(truth),
                                                            backend.forward([x[:3] for x in items_fn(truth)])):
        per_cell = np.asarray(logp)[probe.cell_positions(view_grid.shape)][..., :10]
        back = backend.ArcDataset.invert_mod(per_cell, view)
        assert back.shape == (3, 5, 10)
        assert np.array_equal(back.argmax(-1), truth), view                       # colours and positions
        confidence = probe.cell_confidence(truth, back)
        assert np.unravel_index(confidence.argmin(), confidence.shape) == (1, 3), view
    result = score(truth)
    assert result["passes"] == 8 and len(result["nlls"]) == 8
    assert probe.confidence_order(truth, result["colour_logp"])[0] == (1, 3)


def test_near_miss_is_localised_preferred_and_recovered(monkeypatch, workspace):
    probe = load_probe(monkeypatch, workspace)
    backend = mock_backend(workspace)
    _, score = scorer(probe, backend, "aaaa0001_0")
    truth = np.array(SOLUTIONS["aaaa0001"][0])
    start = probe.apply_wrong_cells(truth, TEST_TARGETS["near_miss"]["aaaa0001_0"]["wrong_cells"])
    record = probe.probe_output("aaaa0001_0", "near_miss", truth, start, score)
    assert record["localised"] and record["preferred"] and record["nll_truth"] < record["nll_start"]
    assert sorted(record["wrong_cell_confidence_ranks"]) == [1, 2] and record["truth_colour_ranks"] == [1, 1]
    repair = record["repair"]
    assert repair["recovered"] and repair["changed"] and repair["final_cells_off"] == 0
    assert [r["accepted"] for r in repair["rounds"]] == [True, True, False]
    assert repair["passes"] == 8 * (1 + 3 * 4) and 0 <= repair["seconds_edits"] <= repair["seconds"]


def test_control_unchanged_and_confident_mistakes_are_reported(monkeypatch, workspace):
    probe = load_probe(monkeypatch, workspace)
    backend = mock_backend(workspace)
    _, score = scorer(probe, backend, "bbbb0002_0")
    truth = np.array(SOLUTIONS["bbbb0002"][0])
    control = probe.probe_output("bbbb0002_0", "control", truth, truth, score)
    assert not control["repair"]["changed"] and [r["accepted"] for r in control["repair"]["rounds"]] == [False]
    assert control["repair"]["passes"] == 8 * (1 + 4) and "localised" not in control

    _, score = scorer(probe, backend, "cccc0003_0")           # the model believes the near-miss's wrong colour
    truth = np.array(SOLUTIONS["cccc0003"][0])
    start = probe.apply_wrong_cells(truth, [[1, 1, 8]])
    stuck = probe.probe_output("cccc0003_0", "near_miss", truth, start, score)
    assert not stuck["localised"] and not stuck["preferred"] and not stuck["repair"]["recovered"]
    assert stuck["wrong_cell_confidence_ranks"] == [16]

    _, score = scorer(probe, backend, "dddd0004_0")           # the model believes a wrong colour in a correct grid
    truth = np.array(SOLUTIONS["dddd0004"][0])
    corrupted = probe.probe_output("dddd0004_0", "control", truth, truth, score)
    assert corrupted["repair"]["changed"] and corrupted["repair"]["final_cells_off"] == 1


def test_reply_token_layout_is_checked(monkeypatch, workspace):
    probe = load_probe(monkeypatch, workspace)
    backend = mock_backend(workspace)
    items_fn, _ = scorer(probe, backend, "bbbb0002_0")

    def wrong(items):
        return [([0] + ids, logp) for ids, logp in backend.forward(items)]
    with pytest.raises(RuntimeError, match="one token per cell"):
        probe.score_grid(np.array(SOLUTIONS["bbbb0002"][0]), items_fn, wrong, backend.ArcDataset.invert_mod)


def make_records(near=13, controls=13, localised=7, preferred=10, recovered=4, changed=0, seconds=20.0):
    records = [{"key": f"n{i:02d}", "role": "near_miss", "localised": i < localised, "preferred": i < preferred,
                "repair": {"recovered": i < recovered, "changed": True, "seconds": seconds,
                           "seconds_edits": 3 * seconds}} for i in range(near)]
    records += [{"key": f"c{i:02d}", "role": "control",
                 "repair": {"recovered": True, "changed": i < changed, "seconds": seconds,
                            "seconds_edits": seconds / 2}} for i in range(controls)]
    targets = [(f"n{i:02d}", "near_miss", []) for i in range(13)] + [(f"c{i:02d}", "control", []) for i in range(13)]
    return records, targets


def test_verdict_applies_the_preregistered_rules(monkeypatch, workspace):
    probe = load_probe(monkeypatch, workspace)
    assert probe.GO == {"localised_share": 0.5, "preferred_share": 0.7, "recovered": 4, "controls_changed": 0,
                        "seconds_per_output": 25.0}
    assert probe.verdict(*make_records())["decision"] == "GO"                 # 7/13, 10/13, 4, 0, 20 s
    reported = probe.verdict(*make_records())["values"]["submission_seconds_per_output"]   # not part of the decision
    assert reported == pytest.approx(10 / 172 * 60 + 162 / 172 * 10)
    assert probe.verdict(*make_records(localised=6))["decision"] == "NO-GO"   # 6/13 < 50 %
    assert probe.verdict(*make_records(preferred=9))["decision"] == "NO-GO"  # 9/13 < 70 %
    assert probe.verdict(*make_records(recovered=3))["decision"] == "REPORT-NO-BUILD"
    assert probe.verdict(*make_records(changed=1))["decision"] == "REPORT-NO-BUILD"
    # (5) is judged on the submission cost (owner's option B): 30 s per output in the sample is 19.4 s in a submission
    slow_sample = probe.verdict(*make_records(seconds=30.0))
    assert slow_sample["values"]["seconds_per_output"] == 30.0 and slow_sample["decision"] == "GO"
    assert slow_sample["values"]["submission_seconds_per_output"] == pytest.approx(10 / 172 * 90 + 162 / 172 * 15)
    too_slow = probe.verdict(*make_records(seconds=60.0))                   # submission cost 38.7 s
    assert not too_slow["criteria"]["5_seconds"] and too_slow["decision"] == "REPORT-NO-BUILD"
    records, targets = make_records()
    records[0] = {"key": "n00", "role": "near_miss", "error": "OOM"}
    summary = probe.verdict(records, targets)
    assert summary["decision"] == "INCONCLUSIVE" and summary["missing"] == ["n00"]
    assert probe.verdict(*make_records(controls=12))["decision"] == "INCONCLUSIVE"


# ---------------- fidelity to the submission notebook's NVARC ----------------

def keyword_literals(call):
    return {k.arg: ast.literal_eval(k.value) for k in call.keywords}


def dict_call(tree, target):
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and getattr(node.value.func, "id", "") == "dict":
            name = node.targets[0]
            if ast.unparse(name) == target:
                return keyword_literals(node.value)
    raise AssertionError(target)


def call_keywords(tree, attribute):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith(attribute):
            return {k.arg: ast.unparse(k.value) for k in node.keywords}
    raise AssertionError(attribute)


def test_ttt_and_scoring_are_nvarcs():
    solver = baseline_cell("arc_solver.py").split("\n", 1)[1]
    with open(PROBE, encoding="utf-8") as handle:
        probe = handle.read()
    nv, e3 = ast.parse(solver), ast.parse(probe)
    assert dict_call(nv, "peft_params") == dict_call(e3, "peft_params")
    assert dict_call(nv, "train_args") == dict_call(e3, "self.train_args")
    nv_load, e3_load = call_keywords(nv, "FastLanguageModel.from_pretrained"), call_keywords(e3, "FastLanguageModel.from_pretrained")
    assert {k: v for k, v in nv_load.items() if k not in ("model_name", "max_seq_length")} == \
           {k: v for k, v in e3_load.items() if k not in ("model_name", "max_seq_length")}
    assert "max_seq_length = 8192" in solver and "self.max_seq_length = 8192" in probe
    for statement in ("train_ds = puzzle_ds.augment(n=16, shfl_keys=True, seed=1)",
                      'train_ds = train_ds.cut_to_len(formatter=formatter, name="text", max_len=max_seq_length)',
                      "model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)",
                      'dataset_text_field="text"', "FastLanguageModel.for_training(model)",
                      "FastLanguageModel.for_inference(model)", 'adapter_name="default"'):
        assert statement in solver and statement in probe, statement
    assert "param.data = param.data.to(torch.bfloat16)" in solver and "param.data = param.data.to(torch.bfloat16)" in probe
    # scoring views: NVARC augments each candidate (seed per output) and cuts inputs to max_seq_length - max_new_tokens
    assert "aug_dataset.augment(seed=hash(bk) % 1024**2)" in solver
    assert 'cut_to_len(formatter=formatter, name="input", max_len=max_seq_length-max_new_tokens)' in solver
    assert 'dataset.cut_to_len(formatter=formatter, name="input", max_len=max_len)' in probe
    assert "max_len = backend.max_seq_length - backend.max_new_tokens" in probe
    # forward pass = calc_scores: separate encodes, PAD padding, log_softmax, reply logits from query_length - 1
    for fragment in ("outputs.logits.float().cpu().log_softmax(-1)", "return_dict=True, use_cache=True"):
        assert fragment in solver and fragment in probe
    assert "logits[query_length-1:query_length-1+len(answer_tokens)]" in solver
    assert "row[n - 1:n - 1 + len(answer_ids), :16]" in probe


def test_token_ids_match_nvarcs_vocabulary(monkeypatch, workspace):
    solver = baseline_cell("arc_solver.py").split("\n", 1)[1]
    tree = ast.parse(solver)
    vocab = next(ast.literal_eval(n.value) for n in ast.walk(tree)
                 if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "ARC_VOCAB")
    probe = load_probe(monkeypatch, workspace)
    assert [vocab[str(d)] for d in range(10)] == list(range(10))
    assert vocab["Ċ"] == probe.NEWLINE_ID == 10 and vocab["<|im_end|>"] == probe.EOS_ID == 15
    assert "PAD_ID = 13" in solver and "EOS_ID = 15" in solver


def test_notebook_is_nvarcs_pattern_built_from_the_submission_notebook():
    with open(NOTEBOOK, encoding="utf-8") as handle:
        notebook = json.load(handle)
    assert notebook == json.loads(json.dumps(make_e3_notebook.build()))
    sources = ["".join(c["source"]) for c in notebook["cells"]]
    assert sources[0] == "!pip uninstall -y tensorflow"
    assert sources[1] == baseline_cell("arc_loader.py") and sources[2] == baseline_cell("arc_solver.py")
    with open(PROBE, encoding="utf-8") as handle:
        assert sources[3] == "%%writefile e3_repair_probe.py\n" + handle.read()
    with open(BASELINE, encoding="utf-8") as handle:
        baseline = ["".join(c["source"]) for c in json.load(handle)["cells"] if c["cell_type"] == "code"]
    starter = next(s for s in baseline if "python starter.py" in s)
    assert sources[4].split(" python ")[0] == starter.split(" python ")[0]           # NVARC's environment variables
    assert sources[4].endswith("python e3_repair_probe.py") and len(sources) == 5


def test_metadata_matches_the_submission_environment():
    with open(METADATA) as handle:
        e3 = json.load(handle)
    with open(BASELINE_METADATA) as handle:
        base = json.load(handle)
    for key in ("docker_image", "docker_image_pinning_type", "kernel_sources", "model_sources",
                "competition_sources", "machine_shape", "enable_gpu", "enable_internet", "dataset_sources"):
        assert e3[key] == base[key], key
    assert e3["id"] == "abijit111/e3-repair-probe" and e3["is_private"] and e3["kernel_type"] == "notebook"
    assert e3["code_file"] == "e3-repair-probe.ipynb" and e3["id"] != base["id"]


# ---------------- the hardcoded targets ----------------

def test_targets_are_the_preregistered_sets(monkeypatch, workspace):
    probe = load_probe(monkeypatch, workspace)
    with open(TARGETS) as handle:
        registered = json.load(handle)
    assert probe.NEAR_MISS == {k: v["wrong_cells"] for k, v in registered["near_miss"].items()}
    assert probe.CONTROLS == registered["controls"]
    tasks = [k.split("_")[0] for k in list(probe.NEAR_MISS) + probe.CONTROLS]
    assert len(probe.NEAR_MISS) == 13 and len(probe.CONTROLS) == 13 and len(set(tasks)) == 26
    assert all(1 <= len(cells) <= 3 for cells in probe.NEAR_MISS.values())
    with open(PLAN, encoding="utf-8") as handle:
        plan = handle.read()
    assert all(key in plan for key in probe.NEAR_MISS) and all(key.split("_")[0] in plan for key in probe.CONTROLS)
    assert [(k, r) for k, r, _ in probe.load_targets()] == \
           [(k, "near_miss") for k in sorted(probe.NEAR_MISS)] + [(k, "control") for k in probe.CONTROLS]


@pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "arc-agi_evaluation_solutions.json")),
                    reason="evaluation data not downloaded (see README)")
def test_targets_against_the_evaluation_solutions(monkeypatch, workspace):
    probe = load_probe(monkeypatch, workspace)
    with open(os.path.join(DATA, "arc-agi_evaluation_solutions.json")) as handle:
        solutions = json.load(handle)
    for key, cells in probe.NEAR_MISS.items():
        task, index = key.split("_")
        truth = np.array(solutions[task][int(index)])
        start = probe.apply_wrong_cells(truth, cells)                   # raises if a cell already had that colour
        assert 1 <= int((start != truth).sum()) <= 3
    for key in probe.CONTROLS:
        task, index = key.split("_")
        assert index == "0" and len(solutions[task]) == 1


# ---------------- whole kernel, 2 spawned workers ----------------

def run_kernel(workspace, **env):
    settings = {k: v for k, v in os.environ.items() if not k.startswith("E3_")}
    settings.update({"E3_NVARC_DIR": str(workspace / "nvarc"), "E3_DATA_DIR": str(workspace / "data"),
                     "E3_OUT_DIR": str(workspace / "out"), "E3_TARGETS_JSON": str(workspace / "targets.json"),
                     "E3_BACKEND": MOCK, "E3_WORKERS": "2", "E3_MOCK_CONFIG": json.dumps(MOCK_CONFIG),
                     "E3_GLOBAL_MINUTES": "5", "PYTHONIOENCODING": "utf-8"})
    settings.update({k: str(v) for k, v in env.items()})
    completed = subprocess.run([sys.executable, PROBE], cwd=str(workspace), env=settings, capture_output=True,
                               text=True, timeout=300)
    assert completed.returncode == 0, completed.stderr[-3000:]
    with open(workspace / "out" / "e3_results.json") as handle:
        return json.load(handle), completed.stdout


def test_full_run_with_two_workers(workspace):
    results, stdout = run_kernel(workspace)
    records = {r["key"]: r for r in results["records"]}
    assert sorted(records) == ["aaaa0001_0", "bbbb0002_0", "cccc0003_0", "dddd0004_0"]
    assert not any("error" in r for r in records.values()) and not results["worker_errors"]
    assert records["aaaa0001_0"]["repair"]["recovered"] and not records["cccc0003_0"]["repair"]["recovered"]
    assert not records["bbbb0002_0"]["repair"]["changed"] and records["dddd0004_0"]["repair"]["changed"]
    summary = results["summary"]
    assert summary["values"]["localised_share"] == 0.5 and summary["values"]["preferred_share"] == 0.5
    assert summary["values"]["recovered"] == 1 and summary["values"]["controls_changed"] == 1
    assert summary["decision"] == "NO-GO" and summary["missing"] == []
    assert {info["rank"] for info in results["tasks"].values()} <= {0, 1} and len(results["tasks"]) == 4
    assert all(info["ttt"]["global_step"] == 128 for info in results["tasks"].values())
    assert "worker 1 ready" in stdout and "E3 summary" in stdout
    import analyze_e3
    recomputed, identical = analyze_e3.analyze(results)
    assert identical and recomputed["decision"] == "NO-GO"


def test_deadline_and_broken_worker_make_the_run_inconclusive(workspace, tmp_path):
    results, _ = run_kernel(workspace, E3_GLOBAL_MINUTES="0.001", E3_FINISH_RESERVE_SECONDS="0")
    assert results["summary"]["decision"] == "INCONCLUSIVE" and len(results["summary"]["missing"]) == 4
    assert all(info.get("skipped") == "deadline" for info in results["tasks"].values())
    broken = tmp_path / "broken_backend.py"
    broken.write_text("class Backend:\n    def __init__(self, rank, nvarc_dir):\n        raise RuntimeError('no GPU')\n")
    (workspace / "out" / "e3_results.json").unlink()
    for claim in (workspace / "out" / "e3_claims").iterdir():
        claim.unlink()
    for task in (workspace / "out" / "e3_tasks").iterdir():
        task.unlink()
    results, _ = run_kernel(workspace, E3_BACKEND=broken)
    assert len(results["worker_errors"]) == 2 and "no GPU" in results["worker_errors"][0]["error"]
    assert results["summary"]["decision"] == "INCONCLUSIVE" and results["records"] == []


def test_failing_tasks_stop_a_worker_and_a_failed_start_releases_the_next(monkeypatch, workspace, tmp_path):
    failing = tmp_path / "failing_backend.py"
    failing.write_text(f"import importlib.util\nspec = importlib.util.spec_from_file_location('m', {MOCK!r})\n"
                       "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
                       "class Backend(m.Backend):\n    def train(self, puzzle_ds):\n"
                       "        raise RuntimeError('CUDA out of memory')\n")
    results, stdout = run_kernel(workspace, E3_BACKEND=failing, E3_WORKERS="1")
    assert "STOPPED after 2 consecutive task errors" in stdout
    assert len(results["tasks"]) == 2 and all("out of memory" in t["error"] for t in results["tasks"].values())
    assert results["summary"]["decision"] == "INCONCLUSIVE" and len(results["summary"]["missing"]) == 4
    probe = load_probe(monkeypatch, workspace)
    out = tmp_path / "markers"
    out.mkdir()
    probe.wait_for_previous(0, str(out), timeout=0.1)                    # rank 0 never waits
    (out / "e3_worker0_error.json").write_text("{}")
    with pytest.raises(RuntimeError, match="worker 0 failed to start"):
        probe.wait_for_previous(1, str(out), timeout=60, poll=0.01)
    with pytest.raises(RuntimeError, match="did not import"):
        probe.wait_for_previous(2, str(out), timeout=0.05, poll=0.01)
    (out / ".e3_worker1").write_text("Ok")
    probe.wait_for_previous(2, str(out), timeout=0.05, poll=0.01)
