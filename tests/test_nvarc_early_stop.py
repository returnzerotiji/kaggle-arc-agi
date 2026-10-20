"""Tests for the early-stop submission notebook (kernels/nvarc-2026-early-stop, built by tools/make_nvarc_early_stop.py).

The 4-task mock run executes NVARC's real worker loop (arc_solver.py taken from the notebooks, patched and unpatched),
NVARC's real arc_loader.py / arc_decoder.py and the notebooks' final cell, with stub torch / unsloth / peft / datasets
modules, a fake DFS that returns scripted candidate grids per view (written in each view's own orientation and colours
with NVARC's forward_mod) and constant candidate scores. Only the /kaggle paths are redirected. No GPU."""
import ast
import contextlib
import difflib
import json
import logging
import os
import queue
import re
import statistics
import sys
import time
import types
from collections import defaultdict

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BASELINE = os.path.join(ROOT, "kernels", "nvarc-baseline-2026", "nvarc-baseline-2026.ipynb")
EARLY = os.path.join(ROOT, "kernels", "nvarc-2026-early-stop", "nvarc-2026-early-stop.ipynb")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import make_nvarc_early_stop  # noqa: E402
import score_submission  # noqa: E402

DATA_PREFIX = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2"
OUT_PREFIX = "/kaggle/inference_outputs"


def code_cells(path):
    with open(path, encoding="utf-8") as handle:
        return ["".join(c["source"]) for c in json.load(handle)["cells"] if c["cell_type"] == "code"]


def written_file(cells, name):
    found = [c for c in cells if c.startswith(f"%%writefile {name}\n")]
    assert len(found) == 1, name
    return found[0].split("\n", 1)[1]


# ---------------- notebook = submission notebook + the patch, nothing else ----------------

def test_notebook_is_the_submission_notebook_plus_the_patch():
    built, metadata = make_nvarc_early_stop.build()
    with open(EARLY, encoding="utf-8") as handle:
        assert json.load(handle) == json.loads(json.dumps(built))
    with open(BASELINE, encoding="utf-8") as handle:
        baseline = json.load(handle)
    assert built["metadata"] == baseline["metadata"] and len(built["cells"]) == len(baseline["cells"])
    changed = [i for i, (a, b) in enumerate(zip(baseline["cells"], built["cells"])) if a != b]
    assert len(changed) == 1 and "".join(built["cells"][changed[0]]["source"]).startswith("%%writefile arc_solver.py")
    old = written_file(code_cells(BASELINE), "arc_solver.py").splitlines()
    new = written_file(code_cells(EARLY), "arc_solver.py").splitlines()
    removed = [l for l in difflib.ndiff(old, new) if l.startswith("- ")]
    added = [l for l in difflib.ndiff(old, new) if l.startswith("+ ")]
    assert removed == ["-             for subkeys in batches:"]                # nothing else of NVARC is removed
    assert len(added) == 33 and "+             for batch_index, subkeys in enumerate(batches):" in added
    with open(os.path.join(ROOT, "kernels", "nvarc-baseline-2026", "kernel-metadata.json")) as handle:
        base_meta = json.load(handle)
    with open(os.path.join(ROOT, "kernels", "nvarc-2026-early-stop", "kernel-metadata.json")) as handle:
        assert json.load(handle) == metadata
    assert {k: v for k, v in metadata.items() if k not in ("id", "title", "code_file")} == \
           {k: v for k, v in base_meta.items() if k not in ("id", "title", "code_file")}
    assert metadata["id"] == "abijit111/nvarc-2026-early-stop" != base_meta["id"] and metadata["is_private"]


# ---------------- vote_shares exactly as written in the notebook ----------------

def notebook_vote_shares():
    tree = ast.parse(written_file(code_cells(EARLY), "arc_solver.py"))
    nodes = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == "vote_shares")
             or (isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "EARLY_STOP_SHARE")]
    namespace = {"np": np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "arc_solver.py", "exec"), namespace)
    return namespace["vote_shares"], namespace["EARLY_STOP_SHARE"]


def test_vote_shares_follow_kgmon_not_the_raw_count():
    vote_shares, threshold = notebook_vote_shares()
    assert threshold == 0.5
    a, b, c = ("t_0", "A"), ("t_0", "B"), ("t_1", "C")
    # A has more votes (5) but a bad NLL; kgmon (votes - mean NLL) picks B (4 - 0.1 > 5 - 10): share 4/9, not 5/9
    shares = vote_shares({"t_0": {a: 5, b: 4}, "t_1": {c: 3}}, {a: [10.0] * 8, b: [0.1] * 8, c: [1.0] * 8},
                         ["t_0", "t_1", "t_2"])
    assert shares == [4 / 9, 1.0, 0.0]                                  # an output without candidates gives 0.0
    assert vote_shares({"t_0": {a: 4, b: 4}}, {a: [1.0], b: [1.0]}, ["t_0"]) == [0.5]   # a tie is still 0.5


# ---------------- 4-task mock run of NVARC's worker and final cell ----------------

TOKENS = {"<|im_start|>user": 11, "<|im_start|>assistant": 12, "<|im_end|>": 15, "\n": 10}


class Tokenizer:
    PATTERN = re.compile(r"<\|im_start\|>user|<\|im_start\|>assistant|<\|im_end\|>|\n|[0-9]")

    def encode(self, text):
        return [TOKENS[t] if t in TOKENS else int(t) for t in self.PATTERN.findall(text)]

    def decode(self, ids):
        names = {v: k for k, v in TOKENS.items()}
        return "".join(names.get(i, str(i)) for i in ids)


def reply_tokens(grid):
    ids = []
    for index, row in enumerate(np.asarray(grid).tolist()):
        ids += row + ([10] if index < len(grid) - 1 else [])
    return ids + [15]


def stub_modules(tokenizer):
    torch = types.ModuleType("torch")
    torch.float32, torch.bfloat16, torch.long = "float32", "bfloat16", "long"
    torch.no_grad = lambda: (lambda function: function)
    torch.inference_mode = contextlib.nullcontext
    torch.cuda = types.SimpleNamespace(reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 0,
                                       empty_cache=lambda: None)

    class Model:
        device = "cpu"

        def named_parameters(self):
            return []

    class FastLanguageModel:
        from_pretrained = staticmethod(lambda **kwargs: (Model(), tokenizer))
        get_peft_model = staticmethod(lambda model, **kwargs: model)
        for_training = staticmethod(lambda model: model)
        for_inference = staticmethod(lambda model: model)

    class UnslothTrainer:
        def __init__(self, **kwargs):
            self.accelerator = types.SimpleNamespace(unwrap_model=lambda model, keep_fp32_wrapper=False: model)

        def train(self):
            return "TrainOutput(stub)"

    class DataCollatorForLanguageModeling:
        def __init__(self, **kwargs):
            pass

    modules = {name: types.ModuleType(name) for name in ("unsloth", "transformers", "peft", "datasets", "tqdm")}
    modules["unsloth"].__dict__.update(FastLanguageModel=FastLanguageModel, UnslothTrainingArguments=dict,
                                       UnslothTrainer=UnslothTrainer)
    modules["transformers"].__dict__.update(AutoTokenizer=object,
                                            DataCollatorForLanguageModeling=DataCollatorForLanguageModeling)
    modules["peft"].__dict__.update(get_peft_model_state_dict=lambda model, adapter_name: {},
                                    set_peft_model_state_dict=lambda model, weights, adapter_name: None)
    modules["datasets"].Dataset = types.SimpleNamespace(from_list=lambda rows: rows)
    modules["tqdm"].tqdm = lambda iterable, **kwargs: iterable
    modules["torch"] = torch
    return modules


# 4 tasks (one with 2 outputs), non-square grids, many colours. Scripted DFS: grids per view index (NVARC's sorted
# order within an output: 0-7 untransposed, 8-15 transposed).
CHALLENGES = {
    "e000aaa1": {"train": [{"input": [[1, 2, 3]], "output": [[3, 2, 1]]}], "test": [{"input": [[4, 5, 6], [7, 8, 9]]}]},
    "e000bbb2": {"train": [{"input": [[2, 1]], "output": [[1, 2]]}], "test": [{"input": [[3, 4, 5]]}]},
    "e000ccc3": {"train": [{"input": [[0, 1], [2, 3]], "output": [[3, 2], [1, 0]]}], "test": [{"input": [[4, 5], [6, 7]]}]},
    "e000ddd4": {"train": [{"input": [[5]], "output": [[5, 6]]}], "test": [{"input": [[7]]}, {"input": [[8, 1]]}]},
}
A, B, C, D = [[6, 5, 4], [9, 8, 7]], [[1, 2, 3], [4, 5, 7]], [[5, 4, 3]], [[3, 1, 2]]
SOLUTIONS = {"e000aaa1": [A], "e000bbb2": [B], "e000ccc3": [[[7, 6], [5, 4]]], "e000ddd4": [[[7, 8]], [[1, 8, 2]]]}
GRIDS = {
    "e000aaa1_0": lambda v: [A],                                                  # 8/8 -> stop
    "e000bbb2_0": lambda v: [A] if v < 4 else [B],                                # 4/8 exactly 0.5 -> stop
    "e000ccc3_0": lambda v: [[[7, 6], [5, 4]]] if v < 3 or v >= 8 else [[[1, 2], [3, 4]]] if v < 6 else [[[9, 9], [1, 2]]],
    "e000ddd4_0": lambda v: [[[7, 8]], [[8, 7]]] if v == 0 else [[[7, 8]]],         # 8 of 9 votes (2 beams in view 0)
    "e000ddd4_1": lambda v: [C] if v < 2 else [D] if v < 4 else [[[2, 2, 2]]] if v < 6 else [],   # 2/6 -> no stop
}


class ScriptedDFS:
    def __init__(self, arc_dataset, formatter, tokenizer, challenges_path):
        self.forward_mod = arc_dataset.forward_mod
        self.prompts, self.view, self.calls, self.decoded = {}, {}, 0, []
        test_set = arc_dataset.from_file(challenges_path)
        for key in CHALLENGES:                       # the worker's own construction of a task's views
            multi = test_set.change_keys([key]).split_multi_replies()
            eval_ds = multi.augment(n=2, seed=2).cut_to_len(formatter=formatter, name="input",
                                                            max_len=8192 - formatter.max_new_tokens())
            by_output = defaultdict(list)
            for subkey in sorted(eval_ds.keys):
                by_output[subkey.split(".")[0]].append(subkey)
            for subkeys in by_output.values():
                assert len(subkeys) == 16
                for index, subkey in enumerate(subkeys):
                    assert (index >= 8) == ("transpose" in subkey)        # batches 1-2 = the 8 untransposed views
                    self.view[subkey] = index
                    self.prompts[tuple(tokenizer.encode(eval_ds.get(subkey, formatter)["input"]))] = subkey

    def __call__(self, model, tokens, max_new_tokens, max_score, end_time):
        self.calls += 1
        result = []
        for batch_id, prompt in enumerate(tokens):
            subkey = self.prompts[tuple(prompt)]
            self.decoded.append(subkey)
            grids = GRIDS[subkey.split(".")[0]](self.view[subkey])
            beams = [(0.1 * (n + 1), reply_tokens(self.forward_mod(np.array(g), subkey))) for n, g in enumerate(grids)]
            if beams:
                result.append((batch_id, beams))
        return result


def run_notebook(monkeypatch, tmp_path, notebook, name, patch=None):
    """NVARC's worker on the 4 tasks, then the notebook's final cell; returns (submission, log, DFS, view files)."""
    base = tmp_path / name
    src, data, out, cwd = (base / d for d in ("src", "data", "out", "cwd"))
    for d in (src, data, out, cwd):
        d.mkdir(parents=True)
    (data / "arc-agi_evaluation_challenges.json").write_text(json.dumps(CHALLENGES))
    (data / "arc-agi_evaluation_solutions.json").write_text(json.dumps(SOLUTIONS))
    cells = code_cells(notebook)
    for file in ("arc_loader.py", "arc_decoder.py"):
        (src / file).write_text(written_file(cells, file), encoding="utf-8")
    tokenizer = Tokenizer()
    for module_name, module in stub_modules(tokenizer).items():
        monkeypatch.setitem(sys.modules, module_name, module)
    for module_name in ("arc_loader", "arc_decoder"):
        monkeypatch.delitem(sys.modules, module_name, raising=False)
    monkeypatch.syspath_prepend(str(src))
    solver = written_file(cells, "arc_solver.py")
    solver = solver.replace(DATA_PREFIX, data.as_posix()).replace(OUT_PREFIX, out.as_posix())
    assert solver.count(data.as_posix()) == 2 and solver.count(out.as_posix()) == 1   # every path the worker uses
    module = types.ModuleType(f"arc_solver_{name}")
    exec(compile(solver, "arc_solver.py", "exec"), module.__dict__)
    logging.disable(logging.NOTSET)                                   # arc_solver disables logging at import
    from arc_loader import ArcDataset, QwenFormatter
    dfs = ScriptedDFS(ArcDataset, QwenFormatter(tokenizer), tokenizer, str(data / "arc-agi_evaluation_challenges.json"))
    module.inference_turbo_dfs = dfs
    module.calc_scores = lambda queries, answers, tokenizer, model: [1.0] * len(queries)
    module.resolve_nvarc_model_dir = lambda: "stub-model"
    if patch:
        patch(module)
    tasks = queue.Queue()
    for key in sorted(CHALLENGES):
        tasks.put(key)
    tasks.put(None)
    log = io_capture(lambda: module.worker(0, tasks, time.time() + 3600))
    final = [c for c in cells if "load_decoded_results(" in c and not c.startswith("%%")]
    assert len(final) == 1
    final = final[0]
    final = final.replace(DATA_PREFIX, data.as_posix()).replace(OUT_PREFIX, out.as_posix())
    monkeypatch.chdir(cwd)
    log += io_capture(lambda: exec(compile(final, "final_cell", "exec"), {"__name__": "__main__"}))
    with open(cwd / "submission.json") as handle:
        submission = json.load(handle)
    return submission, log, dfs, sorted(os.listdir(out))


def io_capture(function):
    import io
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        function()
    return buffer.getvalue()


def test_four_task_mock_run_stops_exactly_at_half_and_keeps_kaggle_format(monkeypatch, tmp_path):
    early, early_log, early_dfs, early_files = run_notebook(monkeypatch, tmp_path, EARLY, "early")
    base, base_log, base_dfs, base_files = run_notebook(monkeypatch, tmp_path, BASELINE, "base")
    stopped = re.findall(r"early stop for puzzle (\w+): 8-view vote shares (\[[^\]]*\])", early_log)
    assert stopped == [("e000aaa1", "[1.0]"), ("e000bbb2", "[0.5]")]               # >= 0.5, all outputs
    assert "early stop" not in base_log and "early-stop check failed" not in early_log
    by_task = defaultdict(list)
    for subkey in early_dfs.decoded:
        by_task[subkey.split("_")[0]].append(subkey)
    for task in ("e000aaa1", "e000bbb2"):                                          # transposed views skipped
        assert len(by_task[task]) == 8 and not any("transpose" in s for s in by_task[task])
    assert len(by_task["e000ccc3"]) == 16 and len(by_task["e000ddd4"]) == 32       # below 0.5: everything decoded
    assert sorted(early_dfs.decoded) == sorted(s for s in base_dfs.decoded
                                               if not (s.split("_")[0] in ("e000aaa1", "e000bbb2") and "transpose" in s))
    assert (early_dfs.calls, base_dfs.calls) == (16, 20)
    assert len(early_files) == len(base_files) - 16
    # Kaggle's format, every task and output present
    assert score_submission.validate_submission(early, CHALLENGES) == []
    assert score_submission.validate_submission(base, CHALLENGES) == []
    assert set(early) == set(CHALLENGES) and [len(early[t]) for t in sorted(early)] == [1, 1, 1, 2]
    # what each task answers
    assert early["e000aaa1"][0]["attempt_1"] == A == base["e000aaa1"][0]["attempt_1"]
    assert {json.dumps(early["e000bbb2"][0][a]) for a in ("attempt_1", "attempt_2")} == {json.dumps(A), json.dumps(B)}
    assert base["e000bbb2"][0]["attempt_1"] == B                                    # 16 views: B wins 12 to 4
    assert early["e000ccc3"] == base["e000ccc3"] and early["e000ddd4"] == base["e000ddd4"]
    assert early["e000ccc3"][0]["attempt_1"] == SOLUTIONS["e000ccc3"][0]


def test_a_failing_check_decodes_everything_instead_of_crashing(monkeypatch, tmp_path):
    def broken(module):
        def vote_shares(*args):
            raise ValueError("boom")
        module.vote_shares = vote_shares
    early, log, dfs, files = run_notebook(monkeypatch, tmp_path, EARLY, "broken", patch=broken)
    base, _, base_dfs, base_files = run_notebook(monkeypatch, tmp_path, BASELINE, "base")
    assert log.count("early-stop check failed") == 4 and "early stop for puzzle" not in log
    assert sorted(dfs.decoded) == sorted(base_dfs.decoded) and files == base_files and early == base


# ---------------- the same rule on the two public eval runs (dumps not in the repository) ----------------

DUMPS = os.environ.get("NVARC_EVAL_DUMPS")       # folder with defiaudit/ and immu4989/ inference_outputs


@pytest.mark.skipif(not (DUMPS and os.path.isdir(DUMPS)), reason="public NVARC eval dumps not available")
def test_notebook_rule_on_the_public_eval_runs():
    from rerank_candidates import as_grid, load_view_file
    vote_shares, threshold = notebook_vote_shares()
    with open(os.path.join(ROOT, "data", "arc-prize-2026", "arc-agi_evaluation_solutions.json")) as handle:
        solutions = json.load(handle)
    expected = {"defiaudit": (27, set()), "immu4989": (24, {"8f3a5a89_0"})}     # analysis/2026-10-19/nvarc_levers.py
    for run, (n_stopped, gained_expected) in expected.items():
        folder = os.path.join(DUMPS, run, "inference_outputs")
        views = defaultdict(dict)
        for name in os.listdir(folder):
            key, view = name.split(".", 1)
            views[key][view] = load_view_file(os.path.join(folder, name))

        def pool(key, keep):
            votes, scores = defaultdict(int), {}
            for view, samples in views.get(key, {}).items():
                if keep(view):
                    for s in samples:
                        grid = (key, as_grid(s["solution"]))
                        votes[grid] += 1
                        scores[grid] = list(s["score_aug"])
            return votes, scores

        def top2(votes, scores):
            return [g[1] for g in sorted(votes, key=lambda g: votes[g] - statistics.mean(scores[g]), reverse=True)[:2]]

        stopped, lost, gained = 0, [], set()
        for task, outputs in solutions.items():
            keys = [f"{task}_{i}" for i in range(len(outputs))]
            counts, scores = {}, {}
            for key in keys:
                counts[key], s = pool(key, lambda v: "transpose" not in v)
                scores.update(s)
            stop = min(vote_shares(counts, scores, keys)) >= threshold
            stopped += stop
            for i, key in enumerate(keys):
                truth = as_grid(outputs[i])
                full = truth in top2(*pool(key, lambda v: True))
                now = truth in (top2(counts[key], scores) if stop else top2(*pool(key, lambda v: True)))
                if full and not now:
                    lost.append(key)
                if now and not full:
                    gained.add(key)
        assert (stopped, lost, gained) == (n_stopped, [], gained_expected), run
