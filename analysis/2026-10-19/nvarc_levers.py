"""Read-only: NVARC levers simulated on the two public full-eval runs (per-view candidate dumps + their logs).

Usage: python -I nvarc_levers.py <tools dir> <data dir> <per_output.json> <defiaudit views> <defiaudit log>
                                   <immu4989 views> <immu4989 log>
1. where solves, selection misses and near-misses sit by NVARC's task vote share;
2. early stop: decode only the 8 non-transposed views (batches 1-2) on tasks whose 8-view vote is confident;
3. a lower per-task cap than NVARC's 1,200 s (batches that would start after the cap are dropped).
Selection is NVARC's own kgmon on the remaining views (score_aug is per grid, as in NVARC).
"""
import json
import os
import re
import statistics
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, sys.argv[1])
from rerank_candidates import as_grid, load_view_file  # noqa: E402

data_dir, per_output_path = sys.argv[2], sys.argv[3]
runs = {"defiaudit": (sys.argv[4], sys.argv[5]), "immu4989": (sys.argv[6], sys.argv[7])}
sol = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_solutions.json")))
per_output = json.load(open(per_output_path))
TASKS = per_output["tasks"]


def load_views(run_dir):
    out = {}
    for name in os.listdir(run_dir):
        key, view = name.split(".", 1)
        out.setdefault(key, {})[view] = load_view_file(os.path.join(run_dir, name))
    return out


def candidates(view_dict, keep=None):
    pool = {}
    for view, samples in view_dict.items():
        if keep is not None and view not in keep:
            continue
        for s in samples:
            g = as_grid(s["solution"])
            e = pool.setdefault(g, {"beams": [], "aug": list(s["score_aug"])})
            e["beams"].append(float(s["beam_score"]))
    return pool


def ranked(pool):
    return sorted(pool, key=lambda g: len(pool[g]["beams"]) - statistics.mean(pool[g]["aug"]), reverse=True)


def share(pool):
    order = ranked(pool)
    total = sum(len(e["beams"]) for e in pool.values())
    return len(pool[order[0]]["beams"]) / total if order else 0.0


def cells_off(a, b):
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        return None
    return sum(p != q for x, y in zip(a, b) for p, q in zip(x, y))


def parse_log(path):
    """task -> {'start', 'end', 'batches': [(t, [view names])]} from NVARC's per-rank log lines."""
    tasks, current = {}, {}
    for entry in json.load(open(path, encoding="utf-8", errors="replace")):
        t, data = float(entry.get("time", 0)), entry.get("data", "")
        for line in data.splitlines():
            m = re.search(r"\[Rank (\d)\] (.*)", line)
            if not m:
                continue
            rank, msg = int(m.group(1)), m.group(2)
            if msg.startswith("training stats for puzzle"):
                key = msg.split()[4].rstrip(":")
                ttt = float(re.search(r"'train_runtime': ([0-9.]+)", msg).group(1))
                current[rank] = key
                tasks[key] = {"start": t - ttt, "batches": []}
            elif msg.startswith("decoding") and rank in current:
                names = re.findall(r"'([^']+)'", msg)
                tasks[current[rank]]["batches"].append((t, names))
            elif (msg.startswith("finished") or msg.startswith("timeout after")) and rank in current:
                key = re.search(r"[0-9a-f]{8}", msg).group(0)
                if key in tasks and "end" not in tasks[key]:
                    tasks[key]["end"] = t
    return tasks


def solved_outputs(views_by_output, keep_by_output):
    out = {}
    for key, vd in views_by_output.items():
        task, i = key.split("_")
        truth = as_grid(sol[task][int(i)])
        top = ranked(candidates(vd, keep_by_output.get(key)))[:2]
        out[key] = truth in top
    return out


def task_score(solved):
    by_task = {}
    for key, ok in solved.items():
        task = key.split("_")[0]
        by_task.setdefault(task, []).append(ok)
    return 100 * sum(sum(v) / TASKS[t]["m"] for t, v in by_task.items()) / 120


summary = {}
for run, (view_dir, log_path) in runs.items():
    views = load_views(view_dir)
    log = parse_log(log_path)
    task_share = per_output["runs"][run]["task_share"]
    full = solved_outputs(views, {})
    print(f"\n==== {run}: {len(views)} outputs with candidates; kgmon reproduces {sum(full.values())} solved "
          f"({task_score(full):.2f} %)")

    # 1. buckets by NVARC task share
    buckets = {"share >= 0.5": [], "0.25-0.5": [], "share < 0.25": []}
    near = []
    for task, info in TASKS.items():
        s = task_share.get(task, 0.0)
        name = "share >= 0.5" if s >= 0.5 else "0.25-0.5" if s >= 0.25 else "share < 0.25"
        for i in range(info["m"]):
            key = f"{task}_{i}"
            truth = as_grid(sol[task][i])
            pool = candidates(views.get(key, {}))
            order = ranked(pool)
            offs = [cells_off(g, truth) for g in order[:2]]
            row = {"key": key, "share": s, "solved": truth in order[:2], "in_pool": truth in pool,
                   "top1_off": offs[0] if offs else None, "n_cand": len(pool)}
            buckets[name].append(row)
            if offs and offs[0] is not None and 0 < offs[0] <= 3:
                near.append((key, round(s, 2), offs[0], truth in pool, len(truth) * len(truth[0])))
    for name, rows in buckets.items():
        print(f"   {name:12s}: {len(rows):3d} outputs | solved {sum(r['solved'] for r in rows):2d} | in pool, not top-2 "
              f"{sum(r['in_pool'] and not r['solved'] for r in rows):2d} | no candidate {sum(r['n_cand'] == 0 for r in rows):2d} | "
              f"top-1 within 1-3 cells {sum(1 for r in rows if r['top1_off'] and r['top1_off'] <= 3):2d}")
    print(f"   top-1 near-misses (1-3 cells): {len(near)}: {near}")

    # 2. early stop after the 8 non-transposed views
    first_half = {key: {v for v in vd if "transpose" not in v} for key, vd in views.items()}
    share8 = {key: share(candidates(vd, first_half[key])) for key, vd in views.items()}
    for threshold in (0.5, 0.7):
        stop_tasks = {t for t, info in TASKS.items()
                      if all(share8.get(f"{t}_{i}", 0) >= threshold for i in range(info["m"]))}
        keep = {key: first_half[key] for key in views if key.split("_")[0] in stop_tasks}
        solved = solved_outputs(views, keep)
        lost = sorted(k for k in full if full[k] and not solved[k])
        gained = sorted(k for k in full if solved[k] and not full[k])
        saved = 0.0
        for t in stop_tasks:
            e = log.get(t)
            if e and "end" in e:
                transposed = [bt for bt, names in e["batches"] if any("transpose" in n for n in names)]
                if transposed:
                    saved += e["end"] - min(transposed)
        print(f"   early stop at 8-view share >= {threshold}: {len(stop_tasks)} tasks stop early, outputs lost {lost} "
              f"gained {gained} -> {task_score(solved) - task_score(full):+.2f} pts; saves {saved / 3600:.2f} GPU-h")
        summary.setdefault(f"es{threshold}", []).append((len(lost), len(gained), task_score(solved) - task_score(full), saved))

    # 3. lower per-task cap
    for cap in (700, 900):
        keep, saved = {}, 0.0
        for t, e in log.items():
            if "end" not in e:
                continue
            late = [names for bt, names in e["batches"] if bt - e["start"] > cap]
            if late:
                dropped = {n.split(".", 1)[1] for names in late for n in names}
                first_late = min(bt for bt, names in e["batches"] if bt - e["start"] > cap)
                saved += e["end"] - first_late
                for key in views:
                    if key.split("_")[0] == t:
                        keep[key] = {v for v in views[key] if v not in dropped}
        solved = solved_outputs(views, keep)
        lost = sorted(k for k in full if full[k] and not solved[k])
        print(f"   per-task cap {cap} s: {len(keep)} outputs lose views, solved lost {lost} -> "
              f"{task_score(solved) - task_score(full):+.2f} pts; saves {saved / 3600:.2f} GPU-h")
        summary.setdefault(f"cap{cap}", []).append((len(lost), 0, task_score(solved) - task_score(full), saved))

print("\n==== both runs (eval, 120 tasks); hidden run = 240 tasks on 4 GPUs -> wall h saved ~= GPU-h x 2 / 4")
for name, rows in summary.items():
    print(f"   {name}: outputs lost {[r[0] for r in rows]}, gained {[r[1] for r in rows]}, pts "
          f"{[round(r[2], 2) for r in rows]}, GPU-h saved {[round(r[3] / 3600, 2) for r in rows]} -> hidden wall "
          f"~{statistics.mean(r[3] for r in rows) / 3600 * 2 / 4:.2f} h")
