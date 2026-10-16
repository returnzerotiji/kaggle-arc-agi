"""Verify that the harvest notebook keeps the hidden-test path identical and leaks no answers.

Usage: python tools/verify_harvest_patch.py <original.ipynb> <patched.ipynb> <local_data_dir>

Checks
  1. Cell diff: only the starter.py cell changes, plus one inserted archive cell.
  2. Behaviour of starter.py (run for real, with torch mocked):
       rerun mode     -> identical task queue in original and patched notebook
       commit mode    -> original queues 4 eval tasks, patched queues all 120
  3. Archive cell: does nothing in rerun mode; writes the archive in commit mode.
  4. Leakage audit:
       - evaluation solutions are only read in the final cell, inside the non-rerun branch
       - the per-task training data built by the solver contains only the task's train pairs
"""
import ast
import json
import os
import queue
import sys
import tarfile
import tempfile
import types

KAGGLE_DATA_DIR = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2"


def load_cells(path):
    with open(path, encoding="utf-8") as handle:
        notebook = json.load(handle)
    texts = []
    for cell in notebook["cells"]:
        source = cell["source"]
        texts.append("".join(source) if isinstance(source, list) else source)
    return texts


def find_cell(cells, marker):
    for text in cells:
        if marker in text:
            return text
    raise SystemExit(f"cell containing {marker!r} not found")


def strip_magic(cell_text):
    lines = cell_text.splitlines(keepends=True)
    if lines and lines[0].startswith("%%"):
        lines = lines[1:]
    return "".join(lines)


# ---------- check 1: cell diff ----------

def check_cell_diff(original_cells, patched_cells):
    remaining = list(patched_cells)
    unchanged = 0
    changed_originals = []
    for text in original_cells:
        if text in remaining:
            remaining.remove(text)
            unchanged += 1
        else:
            changed_originals.append(text)
    print(f"[1] cells unchanged: {unchanged}/{len(original_cells)}; "
          f"original cells modified: {len(changed_originals)}; new/modified patched cells: {len(remaining)}")
    ok = len(changed_originals) == 1 and "%%writefile starter.py" in changed_originals[0] and len(remaining) == 2
    print(f"    only starter.py modified + 1 archive cell added: {'PASS' if ok else 'FAIL'}")
    return ok


# ---------- check 2: starter.py queue behaviour ----------

class FakeManager:
    def Queue(self):
        return queue.Queue()


class SpawnRecorder:
    def __init__(self):
        self.queued_keys = None

    def spawn(self, function, args, nprocs):
        task_queue = args[0]
        keys = []
        while not task_queue.empty():
            keys.append(task_queue.get())
        self.queued_keys = keys


def install_fake_torch(recorder):
    fake_torch = types.ModuleType("torch")
    fake_mp = types.ModuleType("torch.multiprocessing")
    fake_mp.Manager = FakeManager
    fake_mp.spawn = recorder.spawn
    fake_torch.multiprocessing = fake_mp
    sys.modules["torch"] = fake_torch
    sys.modules["torch.multiprocessing"] = fake_mp


def run_starter(starter_cell, data_dir, rerun):
    source = strip_magic(starter_cell).replace(KAGGLE_DATA_DIR, data_dir.replace("\\", "/"))
    recorder = SpawnRecorder()
    install_fake_torch(recorder)
    saved_argv = sys.argv
    sys.argv = ["starter.py", "--end-time", "0"]
    if rerun:
        os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"
    else:
        os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
    try:
        exec(compile(source, "starter.py", "exec"), {"__name__": "__main__"})
    finally:
        sys.argv = saved_argv
        os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
    return recorder.queued_keys


def check_queues(original_cells, patched_cells, data_dir):
    original_starter = find_cell(original_cells, "%%writefile starter.py")
    patched_starter = find_cell(patched_cells, "%%writefile starter.py")
    with open(os.path.join(data_dir, "arc-agi_test_challenges.json")) as handle:
        test_keys = sorted(json.load(handle))
    rerun_original = run_starter(original_starter, data_dir, rerun=True)
    rerun_patched = run_starter(patched_starter, data_dir, rerun=True)
    commit_original = run_starter(original_starter, data_dir, rerun=False)
    commit_patched = run_starter(patched_starter, data_dir, rerun=False)
    expected_rerun = test_keys + [None] * 4
    rerun_ok = rerun_original == rerun_patched == expected_rerun
    print(f"[2] rerun queue: original {len(rerun_original) - 4} tasks, patched {len(rerun_patched) - 4} tasks, "
          f"identical and = all test tasks in sorted order: {'PASS' if rerun_ok else 'FAIL'}")
    commit_ok = len(commit_original) - 4 == 4 and len(commit_patched) - 4 == 120
    print(f"    commit queue: original {len(commit_original) - 4} eval tasks, patched {len(commit_patched) - 4} "
          f"eval tasks: {'PASS' if commit_ok else 'FAIL'}")
    return rerun_ok and commit_ok


# ---------- check 3: archive cell ----------

def run_archive_cell(archive_cell, rerun):
    with tempfile.TemporaryDirectory() as temp_dir:
        outputs_dir = os.path.join(temp_dir, "inference_outputs").replace("\\", "/")
        working_dir = os.path.join(temp_dir, "working").replace("\\", "/")
        os.makedirs(outputs_dir)
        os.makedirs(working_dir)
        with open(os.path.join(outputs_dir, "abc_0.permute0123456789.ex01"), "wb") as handle:
            handle.write(b"x")
        source = archive_cell.replace("/kaggle/inference_outputs", outputs_dir).replace("/kaggle/working", working_dir)
        if rerun:
            os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"
        try:
            exec(compile(source, "archive_cell", "exec"), {"__name__": "__main__"})
        finally:
            os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
        archive_path = os.path.join(working_dir, "inference_outputs.tar.gz")
        if not os.path.exists(archive_path):
            return None
        with tarfile.open(archive_path) as archive:
            return archive.getnames()


def check_archive_cell(patched_cells):
    archive_cell = find_cell(patched_cells, "inference_outputs.tar.gz")
    in_rerun = run_archive_cell(archive_cell, rerun=True)
    in_commit = run_archive_cell(archive_cell, rerun=False)
    ok = in_rerun is None and in_commit is not None and len(in_commit) >= 2
    print(f"[3] archive cell: rerun mode wrote {'nothing' if in_rerun is None else in_rerun}; "
          f"commit mode archived {in_commit}: {'PASS' if ok else 'FAIL'}")
    return ok


# ---------- check 4: leakage ----------

def solution_reads(cells):
    hits = []
    for index, text in enumerate(cells):
        if "solutions.json" in text or "load_replies(" in text.replace("def load_replies(", ""):
            hits.append(index)
    return hits


def load_replies_only_in_non_rerun_branch(cell_text):
    tree = ast.parse(cell_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "rerun_mode":
            body_source = "".join(ast.unparse(statement) for statement in node.body)
            else_source = "".join(ast.unparse(statement) for statement in node.orelse)
            return "load_replies" not in body_source and "load_replies" in else_source
    return False


def check_training_data_has_no_test_answers(patched_cells, data_dir):
    loader_source = strip_magic(find_cell(patched_cells, "%%writefile arc_loader.py"))
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = object
    sys.modules["transformers"] = fake_transformers
    namespace = {"__name__": "arc_loader"}
    exec(compile(loader_source, "arc_loader.py", "exec"), namespace)
    arc_dataset_class = namespace["ArcDataset"]
    formatter = namespace["QwenFormatter"](tokenizer=None)
    dataset = arc_dataset_class.from_file(os.path.join(data_dir, "arc-agi_evaluation_challenges.json"))
    with open(os.path.join(data_dir, "arc-agi_evaluation_solutions.json")) as handle:
        solutions = json.load(handle)
    violations = 0
    checked = 0
    for key in dataset.keys[:30]:
        puzzle = dataset.change_keys([key])
        training = puzzle.augment(n=2, shfl_keys=True, seed=1)
        if training.replies:
            violations += 1
        for sample in training.as_list(formatter):
            turns = sample["text"].count("<|im_start|>user")
            if turns != len(dataset.queries[key]["train"]):
                violations += 1
            checked += 1
        answer_grids = solutions[key]
        train_outputs = [pair["output"] for pair in dataset.queries[key]["train"]]
        for answer in answer_grids:
            if answer in train_outputs:
                print(f"    note: task {key} has a test answer identical to one of its own train outputs")
    print(f"[4b] TTT training samples checked: {checked} (30 eval tasks); samples with replies or extra turns: {violations}")
    return violations == 0


def check_leakage(patched_cells, data_dir):
    reads = solution_reads(patched_cells)
    last_index = len(patched_cells) - 1
    final_cell_index = None
    for index, text in enumerate(patched_cells):
        if "data.get_submission(" in text:
            final_cell_index = index
    only_final = reads == [final_cell_index]
    branch_ok = load_replies_only_in_non_rerun_branch(patched_cells[final_cell_index])
    print(f"[4a] cells reading evaluation solutions: {reads} (submission cell = {final_cell_index}, last = {last_index}); "
          f"only that cell: {'PASS' if only_final else 'FAIL'}; only in non-rerun branch: {'PASS' if branch_ok else 'FAIL'}")
    training_ok = check_training_data_has_no_test_answers(patched_cells, data_dir)
    print(f"     training data uses train pairs only: {'PASS' if training_ok else 'FAIL'}")
    return only_final and branch_ok and training_ok


def main():
    original_cells = load_cells(sys.argv[1])
    patched_cells = load_cells(sys.argv[2])
    data_dir = sys.argv[3]
    results = [
        check_cell_diff(original_cells, patched_cells),
        check_queues(original_cells, patched_cells, data_dir),
        check_archive_cell(patched_cells),
        check_leakage(patched_cells, data_dir),
    ]
    print("ALL CHECKS PASS" if all(results) else "SOME CHECKS FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
