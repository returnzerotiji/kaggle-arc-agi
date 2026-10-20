"""Simulate decode budgets from per-view dump files: 16 views vs 8 views vs 8+8 views from two independent runs."""
import json, os, re, sys, statistics
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, sys.argv[1])
from rerank_candidates import load_view_file, as_grid, evaluate, task_metric
data_dir, dir_a, dir_b = sys.argv[2], sys.argv[3], sys.argv[4]
ch = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_challenges.json")))
sol = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_solutions.json")))

def views(run_dir):
    """{output_key: {view_name: samples}}"""
    out = {}
    for name in os.listdir(run_dir):
        key, view = name.split(".", 1)
        try:
            out.setdefault(key, {})[view] = load_view_file(os.path.join(run_dir, name))
        except Exception:
            pass
    return out

def halves(view_names):
    """Split views into two halves: for each geometry (view name without permute/ex parts) keep variant 0 vs 1."""
    by_geo = {}
    for v in sorted(view_names):
        geo = re.sub(r"\.?permute\d+\.ex\d+$", "", v) or "identity"
        by_geo.setdefault(geo, []).append(v)
    h0 = {vs[0] for vs in by_geo.values()}
    return h0, set(view_names) - h0

def build(parts):
    """parts: list of (views_dict, selector) -> merged candidate structure with per-run mean(aug) averaging."""
    merged = {}
    for run_views, select in parts:
        per_run = {}
        for key, vd in run_views.items():
            chosen = select(key, vd)
            for v in chosen:
                for s in vd[v]:
                    g = as_grid(s["solution"])
                    e = per_run.setdefault(key, {}).setdefault(g, {"beams": [], "aug": None})
                    e["beams"].append(float(s["beam_score"])); e["aug"] = [float(x) for x in s["score_aug"]]
        for key, cands in per_run.items():
            for g, e in cands.items():
                t = merged.setdefault(key, {}).setdefault(g, {"beams": [], "augs": []})
                t["beams"] += e["beams"]; t["augs"].append(statistics.mean(e["aug"]))
    for cands in merged.values():
        for e in cands.values():
            e["aug"] = e.pop("augs")
    return merged

A, B = views(dir_a), views(dir_b)
allv = lambda key, vd: list(vd)
h0 = lambda key, vd: [v for v in vd if v in halves(vd)[0]]
h1 = lambda key, vd: [v for v in vd if v in halves(vd)[1]]
scen = {
    "A: 16 views": [(A, allv)], "B: 16 views": [(B, allv)],
    "A: 8 views (half 0)": [(A, h0)], "A: 8 views (half 1)": [(A, h1)],
    "B: 8 views (half 0)": [(B, h0)], "B: 8 views (half 1)": [(B, h1)],
    "A half0 + B half1 (16 views, 2 LoRAs)": [(A, h0), (B, h1)],
    "A half1 + B half0 (16 views, 2 LoRAs)": [(A, h1), (B, h0)],
    "A + B all (32 views, 2x compute)": [(A, allv), (B, allv)],
}
base = {}
for name, parts in scen.items():
    run = build(parts)
    s = evaluate(run, "kgmon", ch, sol)
    oracle = sum(1 for k, c in run.items() for t, i in [k.rsplit("_", 1)] if as_grid(sol[t][int(i)]) in c)
    print(f"{name:42s} kgmon {sum(s.values()):3d}/172 outputs  official {task_metric(s, ch):6.2f}%  oracle {oracle}")

# Exploratory (NOT pre-registered): NVARC+ attempt rule = keep pass A's kgmon top-1; attempt_2 = best pooled grid != that.
from rerank_candidates import kgmon
def nvarc_plus(parts_a, parts_b):
    ra, pooled = build(parts_a), build(parts_a + parts_b)
    solved = {}
    for t, task in ch.items():
        for i in range(len(task["test"])):
            k = f"{t}_{i}"; ans = as_grid(sol[t][i])
            first = max(ra[k], key=lambda g: kgmon(ra[k][g])) if k in ra else None
            order = sorted(pooled.get(k, {}), key=lambda g: kgmon(pooled[k][g]), reverse=True)
            if first is None:
                picks = order[:2]
            else:
                picks = [first] + [g for g in order if g != first][:1]
            solved[k] = ans in picks
    return solved
for label, pa, pb in (("A half0 + B half1", [(A, h0)], [(B, h1)]), ("A half1 + B half0", [(A, h1)], [(B, h0)]),
                      ("B half0 + A half1", [(B, h0)], [(A, h1)]), ("A all + B all (2x)", [(A, allv)], [(B, allv)])):
    s = nvarc_plus(pa, pb)
    print(f"NVARC+ attempt rule, {label:22s} kgmon-A-top1 + pooled-next: {sum(s.values()):3d}/172 outputs  official {task_metric(s, ch):6.2f}%")
