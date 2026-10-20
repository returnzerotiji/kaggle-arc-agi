"""Per-output NVARC data on the 120 evaluation tasks for three runs, for exact 2-attempt hybrid scoring (E2b plan v2).

Usage: python -I nvarc_per_output.py <tools_dir> <data_dir> <dump A> <dump B> <rokaiya submission.json>
                                     <arcprize_qwen3.8-27b_results.txt> <out.json>

Per task: number of test outputs M, ARC Prize's Qwen3.8 xhigh result, and the E2b stratum (same definitions as
e2b_design.py). Per run and output: attempt_1 / attempt_2 correct, the two attempt grids, and for the two candidate
dumps the whole candidate pool in kgmon order (grid, occurrences, mean augmentation NLL) and the top candidate's vote
share. Per run and task: the lowest vote share over the task's outputs (the confidence gate used at test time).
Used by tools/analyze_e2b.py; derived data only (no solutions are stored).
"""
import json
import os
import re
import statistics
import sys

sys.path.insert(0, sys.argv[1])
from rerank_candidates import as_grid, kgmon, load_run  # noqa: E402

data_dir, dump_a, dump_b, rokaiya_path, arcprize_path, out_path = sys.argv[2:8]
challenges = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_challenges.json")))
solutions = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_solutions.json")))
rokaiya = json.load(open(rokaiya_path))

lines = [line.strip() for line in open(arcprize_path, encoding="utf-8")]
start, end = lines.index("ARC-AGI-2 Public Eval"), lines.index("ARC-AGI-1 Public Eval")
arc_prize_xhigh = {}
for i in range(start, end):
    if re.fullmatch(r"[0-9a-f]{8}", lines[i]):
        marks = [x for x in lines[i + 1:i + 12] if x in ("✓", "✗")][:4]
        if len(marks) == 4:
            arc_prize_xhigh[lines[i]] = marks[0] == "✓"
assert len(arc_prize_xhigh) == 120


def as_list(grid):
    return [list(row) for row in grid] if grid is not None else None


runs = {}
for name, path in (("defiaudit", dump_a), ("immu4989", dump_b)):
    run, skipped = load_run(path)
    assert skipped == 0, (name, skipped)
    outputs, task_share = {}, {}
    for task_id, task in challenges.items():
        shares = []
        for index in range(len(task["test"])):
            key, answer = f"{task_id}_{index}", as_grid(solutions[task_id][index])
            candidates = run.get(key, {})
            order = sorted(candidates, key=lambda grid: kgmon(candidates[grid]), reverse=True)
            total = sum(len(entry["beams"]) for entry in candidates.values())
            share = len(candidates[order[0]]["beams"]) / total if order else 0.0
            shares.append(share)
            outputs[key] = {
                "a1": bool(order) and order[0] == answer,
                "a2": len(order) > 1 and order[1] == answer,
                "g1": as_list(order[0]) if order else None,
                "g2": as_list(order[1]) if len(order) > 1 else None,
                "share": round(share, 4),
                "correct_rank": order.index(answer) + 1 if answer in order else None,
                "pool": [{"grid": as_list(grid), "n": len(candidates[grid]["beams"]),
                          "mean_aug": round(statistics.mean(candidates[grid]["aug"]), 4)} for grid in order],
            }
        task_share[task_id] = round(min(shares), 4)
    runs[name] = {"outputs": outputs, "task_share": task_share}

outputs = {}
for task_id, task in challenges.items():
    for index in range(len(task["test"])):
        answer = as_grid(solutions[task_id][index])
        first, second = as_grid(rokaiya[task_id][index]["attempt_1"]), as_grid(rokaiya[task_id][index]["attempt_2"])
        outputs[f"{task_id}_{index}"] = {"a1": first == answer, "a2": second == answer,
                                         "g1": as_list(first), "g2": as_list(second)}
runs["rokaiya"] = {"outputs": outputs, "task_share": None}


def full_solve(run, task_id):
    m = len(challenges[task_id]["test"])
    return all(runs[run]["outputs"][f"{task_id}_{i}"]["a1"] or runs[run]["outputs"][f"{task_id}_{i}"]["a2"]
               for i in range(m))


tasks = {}
for task_id, task in challenges.items():
    nvarc_solved = sum(full_solve(run, task_id) for run in runs) >= 2
    qwen = arc_prize_xhigh[task_id]
    stratum = ("both" if nvarc_solved else "qwen_only") if qwen else ("nvarc_only" if nvarc_solved else "neither")
    tasks[task_id] = {"m": len(task["test"]), "arc_prize_xhigh": qwen, "stratum": stratum}

counts = {s: sum(t["stratum"] == s for t in tasks.values()) for s in ("qwen_only", "both", "nvarc_only", "neither")}
print("strata:", counts)
for run in runs:
    score = 100 * statistics.mean(
        sum(runs[run]["outputs"][f"{t}_{i}"]["a1"] or runs[run]["outputs"][f"{t}_{i}"]["a2"] for i in range(v["m"]))
        / v["m"] for t, v in tasks.items())
    print(f"{run:10s} official score (both attempts) {score:.2f} %")
json.dump({"source": "three NVARC runs on the public evaluation set (see analysis/2026-10-18/README.md)",
           "tasks": tasks, "runs": runs}, open(out_path, "w"), separators=(",", ":"))
