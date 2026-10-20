"""Compare candidate-selection rules on NVARC candidate dumps (CPU only, paired on identical candidates).

Usage: python -I tools/rerank_candidates.py <data_dir> <run> [<run> ...]

<run> is either a folder of NVARC "inference_outputs" files (one bz2 pickle per decoded view, named
<task>_<output>.<view>, containing a list of {"beam_score", "score_aug", "solution"} dicts), or a
candidates.json export {output_key: {"candidates": [those dicts]}}.
These files come from other people's public notebooks, so they are untrusted: they are loaded
with a restricted unpickler that only rebuilds numpy arrays and plain Python values.

The rules and the acceptance criteria are fixed in EXPERIMENTS.md ("Exact formulas, fixed
2026-10-18 BEFORE loading any candidate file"). Official metric: mean over tasks of the
fraction of the task's test outputs solved by attempt_1 or attempt_2.
"""
import bz2
import io
import json
import os
import pickle
import statistics
import sys

ALLOWED_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class RestrictedUnpickler(pickle.Unpickler):

    def find_class(self, module, name):
        if (module, name) in ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load_view_file(path):
    with bz2.BZ2File(path) as handle:
        return RestrictedUnpickler(io.BytesIO(handle.read())).load()


def as_grid(solution):
    return tuple(tuple(int(value) for value in row) for row in solution)


def load_samples(run_path):
    """Yield (output_key, samples) per file of a dump folder, or per output of a candidates.json export."""
    if run_path.endswith(".json"):
        for output_key, entry in json.load(open(run_path, encoding="utf-8")).items():
            yield output_key, entry["candidates"]
        return
    for name in sorted(os.listdir(run_path)):
        try:
            yield name.split(".")[0], load_view_file(os.path.join(run_path, name))
        except Exception as error:
            print(f"   skipped {name}: {error}")
            yield name.split(".")[0], None


def load_run(run_path):
    """Return {output_key: {grid: {"beams": [...], "aug": [...]}}} for one run."""
    run = {}
    skipped = 0
    for output_key, samples in load_samples(run_path):
        if samples is None:
            skipped += 1
            continue
        for sample in samples:
            grid = as_grid(sample["solution"])
            entry = run.setdefault(output_key, {}).setdefault(grid, {"beams": [], "aug": None})
            entry["beams"].append(float(sample["beam_score"]))
            entry["aug"] = [float(value) for value in sample["score_aug"]]
    return run, skipped


def kgmon(entry):
    return len(entry["beams"]) - statistics.mean(entry["aug"])


def probmul_3(entry):
    return sum(3 - beam for beam in entry["beams"]) + sum(3 - value for value in entry["aug"])


def peak_rule(beta):
    return lambda entry: kgmon(entry) - beta * min(entry["beams"])


def median_rule(entry):
    return len(entry["beams"]) - statistics.median(entry["aug"])


def trimmed_rule(entry):
    return len(entry["beams"]) - statistics.mean(sorted(entry["aug"])[:-2])


def alpha_rule(alpha):
    return lambda entry: len(entry["beams"]) - alpha * statistics.mean(entry["aug"])


SCORE_RULES = {
    "kgmon": kgmon,
    "R1(b=1)": peak_rule(1),
    "R1(b=3)": peak_rule(3),
    "R2a median": median_rule,
    "R2b trimmed": trimmed_rule,
    "R3(a=0.5)": alpha_rule(0.5),
    "R3(a=2)": alpha_rule(2),
    "R6 probmul_3": probmul_3,
}


def colours(grid):
    return {value for row in grid for value in row}


def allowed_colours(task, output_index):
    allowed = colours(task["test"][output_index]["input"])
    for pair in task["train"]:
        allowed |= colours(pair["output"])
    return allowed


def ranked(candidates, rule):
    return sorted(candidates, key=lambda grid: rule(candidates[grid]), reverse=True)


def differs_much(first, second):
    if len(first) != len(second) or len(first[0]) != len(second[0]):
        return True
    return sum(a != b for row_a, row_b in zip(first, second) for a, b in zip(row_a, row_b)) > 2


def top2(candidates, rule_name, task, output_index):
    if rule_name == "R4 colour":
        allowed = allowed_colours(task, output_index)
        kept = {grid: entry for grid, entry in candidates.items() if colours(grid) <= allowed}
        return ranked(kept or candidates, kgmon)[:2]
    order = ranked(candidates, kgmon if rule_name == "R5 diverse" else SCORE_RULES[rule_name])
    if rule_name == "R5 diverse" and order:
        rest = [grid for grid in order[1:] if differs_much(order[0], grid)]
        return [order[0]] + rest[:1]
    return order[:2]


def evaluate(run, rule_name, challenges, solutions):
    """Return {output_key: solved?} for every test output of every task."""
    result = {}
    for task_id, task in challenges.items():
        for index in range(len(task["test"])):
            key = f"{task_id}_{index}"
            answer = as_grid(solutions[task_id][index])
            candidates = run.get(key, {})
            result[key] = answer in top2(candidates, rule_name, task, index) if candidates else False
    return result


def task_metric(solved, challenges):
    per_task = []
    for task_id, task in challenges.items():
        outputs = len(task["test"])
        per_task.append(sum(solved[f"{task_id}_{index}"] for index in range(outputs)) / outputs)
    return 100 * sum(per_task) / len(per_task)


def merge_runs(runs):
    merged = {}
    for run in runs:
        for key, candidates in run.items():
            for grid, entry in candidates.items():
                target = merged.setdefault(key, {}).setdefault(grid, {"beams": [], "augs": []})
                target["beams"].extend(entry["beams"])
                target["augs"].append(statistics.mean(entry["aug"]))
    for candidates in merged.values():
        for entry in candidates.values():
            # one "aug" list whose mean equals the mean over runs of each run's mean(a)
            entry["aug"] = entry.pop("augs")
    return merged


def fold(key):
    return 0 if int(key[0], 16) < 8 else 1


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data_dir, run_dirs = sys.argv[1], sys.argv[2:]
    challenges = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_challenges.json")))
    solutions = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_solutions.json")))
    total_outputs = sum(len(task["test"]) for task in challenges.values())

    runs = []
    for run_dir in run_dirs:
        run, skipped = load_run(run_dir)
        runs.append(run)
        oracle = {key: any(as_grid(solutions[key.rsplit("_", 1)[0]][int(key.rsplit("_", 1)[1])]) == grid for grid in cands)
                  for key, cands in run.items()}
        print(f"{run_dir}: {len(run)} outputs with candidates, {sum(len(c) for c in run.values())} distinct grids, "
              f"skipped files {skipped}; oracle (correct grid anywhere) {sum(oracle.values())}/{total_outputs} outputs")

    rule_names = list(SCORE_RULES) + ["R4 colour", "R5 diverse"]
    summary = {name: {"wins": 0, "losses": 0, "fold_net": [0, 0], "per_run_net": []} for name in rule_names}
    print(f"\n{'rule':14s}" + "".join(f"  run{index + 1}: outputs  task-metric  +/- vs kgmon" for index in range(len(runs))))
    for name in rule_names:
        line = f"{name:14s}"
        for run in runs:
            base = evaluate(run, "kgmon", challenges, solutions)
            solved = evaluate(run, name, challenges, solutions)
            wins = [key for key in solved if solved[key] and not base[key]]
            losses = [key for key in solved if base[key] and not solved[key]]
            summary[name]["wins"] += len(wins)
            summary[name]["losses"] += len(losses)
            summary[name]["per_run_net"].append(len(wins) - len(losses))
            for key in wins:
                summary[name]["fold_net"][fold(key)] += 1
            for key in losses:
                summary[name]["fold_net"][fold(key)] -= 1
            line += f"  {sum(solved.values()):>10d}/{total_outputs}  {task_metric(solved, challenges):10.2f}  +{len(wins)}/-{len(losses)}  "
        print(line)

    print("\nPre-registered acceptance (summed over runs): net >= +3, losses <= 2, net > 0 in both folds, net >= 0 per run")
    for name in rule_names[1:]:
        entry = summary[name]
        net = entry["wins"] - entry["losses"]
        accepted = (net >= 3 and entry["losses"] <= 2 and min(entry["fold_net"]) > 0 and min(entry["per_run_net"]) >= 0)
        print(f"  {name:14s} net {net:+d} (wins {entry['wins']}, losses {entry['losses']}), folds {entry['fold_net']}, "
              f"per run {entry['per_run_net']} -> {'ACCEPT' if accepted else 'reject'}")

    if len(runs) >= 2:
        merged = merge_runs(runs)
        solved = evaluate(merged, "kgmon", challenges, solutions)
        print(f"\nPool of all runs (kgmon on merged candidates): {sum(solved.values())}/{total_outputs} outputs, "
              f"task metric {task_metric(solved, challenges):.2f}")
        for index, run in enumerate(runs):
            single = evaluate(run, "kgmon", challenges, solutions)
            wins = sum(solved[key] and not single[key] for key in solved)
            losses = sum(single[key] and not solved[key] for key in solved)
            print(f"   vs run{index + 1} alone: +{wins}/-{losses} outputs")


if __name__ == "__main__":
    main()
