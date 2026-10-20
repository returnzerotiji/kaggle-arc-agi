"""Read-only: empty attempt slots, near-miss repair ceiling and the E3 target/control sets, on the two public NVARC
eval runs (per-view dumps). Usage: python -I nvarc_slots_near_misses.py <tools dir> <data dir> <per_output.json>
<defiaudit views dir> <immu4989 views dir> [<write e3_targets.json>]
E3 near-miss starting grids are stored as cell diffs from the truth (row, column, wrong colour), defiaudit's candidate
when both runs have one, so no evaluation grid is copied into the repository."""
import json
import os
import statistics
import sys

sys.path.insert(0, sys.argv[1])
from rerank_candidates import as_grid, load_view_file  # noqa: E402

sol = json.load(open(os.path.join(sys.argv[2], "arc-agi_evaluation_solutions.json")))
po = json.load(open(sys.argv[3]))
T = po["tasks"]


def metric(solved):
    by_task = {}
    for key, ok in solved.items():
        by_task.setdefault(key.split("_")[0], []).append(ok)
    return 100 * sum(sum(v) / T[t]["m"] for t, v in by_task.items()) / 120


near_union = set()
near_grids = {}                      # output key -> (run, rank, grid), first run wins (defiaudit before immu4989)
for run, view_dir in (("defiaudit", sys.argv[4]), ("immu4989", sys.argv[5])):
    views = {}
    for name in os.listdir(view_dir):
        key, view = name.split(".", 1)
        views.setdefault(key, {})[view] = load_view_file(os.path.join(view_dir, name))
    none, one, near, solved = 0, 0, [], {}
    for task, info in T.items():
        for i in range(info["m"]):
            key, truth = f"{task}_{i}", as_grid(sol[task][i])
            pool = {}
            for samples in views.get(key, {}).values():
                for s in samples:
                    e = pool.setdefault(as_grid(s["solution"]), {"b": [], "a": list(s["score_aug"])})
                    e["b"].append(float(s["beam_score"]))
            order = sorted(pool, key=lambda g: len(pool[g]["b"]) - statistics.mean(pool[g]["a"]), reverse=True)
            solved[key] = truth in order[:2]
            none += not order
            one += len(order) == 1
            for rank, g in enumerate(order[:2], 1):
                if not solved[key] and len(g) == len(truth) and all(len(a) == len(b) for a, b in zip(g, truth)):
                    off = sum(x != y for a, b in zip(g, truth) for x, y in zip(a, b))
                    if 0 < off <= 3:
                        near.append((key, off, rank))
                        near_union.add(key)
                        near_grids.setdefault(key, (run, rank, g))
                        break
    fixed = dict(solved, **{k: True for k, _, _ in near})
    print(f"{run}: no candidate {none}, exactly one candidate {one}; unsolved with a top-2 candidate 1-3 cells off "
          f"{len(near)} {near}; {metric(solved):.2f} % -> {metric(fixed):.2f} % if all repaired")
controls = [t for t in sorted(T) if T[t]["m"] == 1
            and all(po["runs"][r]["outputs"][f"{t}_0"]["a1"] for r in ("defiaudit", "immu4989"))][:13]
print("E3 near-miss outputs (union):", sorted(near_union))
print("E3 controls (first 13 single-output tasks solved at top-1 by both runs):", controls)
if len(sys.argv) > 6:
    targets = {"rule": "near_miss: unsolved outputs whose kgmon top-2 has a candidate 1-3 cells from the truth in either "
                       "public run (defiaudit v38, immu4989), starting grid = that candidate (defiaudit's if both); "
                       "controls: first 13 single-output tasks solved at top-1 by both runs, starting grid = the truth",
               "near_miss": {}, "controls": [f"{t}_0" for t in controls]}
    for key in sorted(near_grids):
        run, rank, g = near_grids[key]
        task, i = key.split("_")
        truth = sol[task][int(i)]
        wrong = [[r, c, g[r][c]] for r in range(len(truth)) for c in range(len(truth[0])) if g[r][c] != truth[r][c]]
        targets["near_miss"][key] = {"source": run, "rank": rank, "wrong_cells": wrong}
    with open(sys.argv[6], "w", encoding="utf-8") as handle:
        json.dump(targets, handle, indent=1)
    print("wrote", sys.argv[6])
