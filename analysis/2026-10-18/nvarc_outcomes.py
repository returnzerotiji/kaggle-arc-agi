"""Per-task NVARC outcomes on the 120 evaluation tasks for three independent runs (derived, small, shareable).

Usage: python -I nvarc_outcomes.py <tools_dir> <data_dir> <dump A> <dump B> <rokaiya submission.json> <out.json>

For every task and run: the fraction of the task's test outputs solved by attempt_1 alone ("top1") and by either
attempt ("top2"); for the two dumps also "share", the lowest vote share of the kgmon top candidate over the task's
outputs (NVARC's confidence; 0 when an output has no candidate). Runs: defiaudit v38 dump, immu4989 dump (kgmon
ranking recomputed from candidates), rokaiya submission (its own attempts, no candidate data).
Used by tools/analyze_e2b.py so the E2b decision does not need the dumps again.
"""
import json
import os
import sys

sys.path.insert(0, sys.argv[1])
from rerank_candidates import as_grid, kgmon, load_run  # noqa: E402

data_dir, dump_a, dump_b, rokaiya_path, out_path = sys.argv[2:7]
challenges = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_challenges.json")))
solutions = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_solutions.json")))
rokaiya = json.load(open(rokaiya_path))
runs = {"defiaudit": load_run(dump_a)[0], "immu4989": load_run(dump_b)[0]}

outcomes = {}
for task_id, task in challenges.items():
    n = len(task["test"])
    entry = {}
    for name, run in runs.items():
        top1 = top2 = 0
        shares = []
        for index in range(n):
            key, answer = f"{task_id}_{index}", as_grid(solutions[task_id][index])
            candidates = run.get(key, {})
            order = sorted(candidates, key=lambda grid: kgmon(candidates[grid]), reverse=True)
            top1 += bool(order) and order[0] == answer
            top2 += answer in order[:2]
            total = sum(len(entry_["beams"]) for entry_ in candidates.values())
            shares.append(len(candidates[order[0]]["beams"]) / total if order else 0.0)
        entry[name] = {"top1": top1 / n, "top2": top2 / n, "share": round(min(shares), 4)}
    top1 = top2 = 0
    for index in range(n):
        answer = as_grid(solutions[task_id][index])
        first, second = as_grid(rokaiya[task_id][index]["attempt_1"]), as_grid(rokaiya[task_id][index]["attempt_2"])
        top1 += first == answer
        top2 += answer in (first, second)
    entry["rokaiya"] = {"top1": top1 / n, "top2": top2 / n}
    outcomes[task_id] = entry

for name in ("defiaudit", "immu4989", "rokaiya"):
    top1 = 100 * sum(o[name]["top1"] for o in outcomes.values()) / len(outcomes)
    top2 = 100 * sum(o[name]["top2"] for o in outcomes.values()) / len(outcomes)
    print(f"{name:10s} official score: attempt_1 only {top1:.2f} %, both attempts {top2:.2f} %")
json.dump({"source": "three NVARC runs on the public evaluation set (see analysis/2026-10-18/README.md)",
           "outcomes": outcomes}, open(out_path, "w"), indent=0)
