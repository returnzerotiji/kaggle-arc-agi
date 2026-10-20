"""Where does NVARC's generator fail? Near-miss distances and coverage by task properties (CPU, eval set)."""
import json, os, sys, statistics, re
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, sys.argv[1])
from rerank_candidates import load_run, as_grid, kgmon
data_dir = sys.argv[2]; runs_paths = sys.argv[3:5]; qwen_txt = sys.argv[5]
ch = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_challenges.json")))
sol = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_solutions.json")))
runs = [load_run(p)[0] for p in runs_paths]
keys = [f"{t}_{i}" for t in ch for i in range(len(ch[t]["test"]))]
def ans(k): t, i = k.rsplit("_", 1); return as_grid(sol[t][int(i)])
def inp(k): t, i = k.rsplit("_", 1); return as_grid(ch[t]["test"][int(i)]["input"])

# --- 1. near-miss distances for outputs where no run generated the answer
rows = []
for k in keys:
    a = ans(k); H, W = len(a), len(a[0])
    gen = any(a in r.get(k, {}) for r in runs)
    best = None
    for r in runs:
        for g in r.get(k, {}):
            if len(g) == H and len(g[0]) == W:
                d = sum(x != y for ra, rb in zip(g, a) for x, y in zip(ra, rb))
                best = d if best is None else min(best, d)
    rows.append((k, gen, best, H * W))
miss = [r for r in rows if not r[1]]
print(f"outputs: {len(rows)}; correct grid generated in >=1 of 2 runs: {sum(r[1] for r in rows)}; never generated: {len(miss)}")
no_same_shape = [r for r in miss if r[2] is None]
print(f"  never-generated with NO same-shape candidate in either run: {len(no_same_shape)}")
cats = [(1, 1), (2, 3), (4, 10), (11, 30), (31, 100), (101, 10**6)]
for lo, hi in cats:
    sel = [r for r in miss if r[2] is not None and lo <= r[2] <= hi]
    print(f"  best same-shape candidate wrong in {lo}-{hi if hi < 10**6 else 'more'} cells: {len(sel)}")
frac = [r[2] / r[3] for r in miss if r[2] is not None]
print(f"  among those with a same-shape candidate: median fraction of cells wrong {statistics.median(frac):.3f}")

# --- 2. coverage by output size / shape relation, NVARC (generated in either run; kgmon solved in either run) vs Qwen xhigh
lines = [l.strip() for l in open(qwen_txt, encoding="utf-8")]
start = lines.index("ARC-AGI-2 Public Eval")
q = {}
for idx in range(start, lines.index("ARC-AGI-1 Public Eval")):
    if re.fullmatch(r"[0-9a-f]{8}", lines[idx]):
        marks = [m for m in lines[idx + 1: idx + 12] if m in ("✓", "✗")][:4]
        if len(marks) == 4: q[lines[idx]] = marks[0] == "✓"
solved_any = {k: any(ans(k) in sorted(r.get(k, {}), key=lambda g: kgmon(r[k][g]), reverse=True)[:2] for r in runs if k in r) for k in keys}
def bucket(n):
    return "<=100" if n <= 100 else "101-400" if n <= 400 else "401-900"
print("\nby output cells:    outputs | NVARC generated(any run) | NVARC selected(any run) | Qwen-xhigh task solved (ARC Prize table)")
for b in ("<=100", "101-400", "401-900"):
    sel = [r for r in rows if bucket(r[3]) == b]
    g = sum(r[1] for r in sel); s = sum(solved_any[r[0]] for r in sel)
    qs = [q.get(r[0].rsplit("_", 1)[0]) for r in sel]
    print(f"  {b:8s} {len(sel):6d} | {g:4d} ({100*g/len(sel):3.0f}%) | {s:4d} ({100*s/len(sel):3.0f}%) | {sum(1 for x in qs if x)}/{sum(1 for x in qs if x is not None)} ({100*sum(1 for x in qs if x)/max(1,sum(1 for x in qs if x is not None)):3.0f}%)")
same = [r for r in rows if (len(ans(r[0])), len(ans(r[0])[0])) == (len(inp(r[0])), len(inp(r[0])[0]))]
diff = [r for r in rows if r not in same]
for name, sel in (("same shape as input", same), ("different shape", diff)):
    g = sum(r[1] for r in sel); qs = [q.get(r[0].rsplit("_", 1)[0]) for r in sel]
    print(f"  {name:20s} {len(sel):4d} outputs | NVARC generated {g} ({100*g/len(sel):.0f}%) | Qwen-xhigh {sum(1 for x in qs if x)}/{len(qs)} ({100*sum(1 for x in qs if x)/len(qs):.0f}%)")
# changed-cell fraction for same-shape outputs
def changed(k):
    a, i = ans(k), inp(k); return sum(x != y for ra, rb in zip(a, i) for x, y in zip(ra, rb)) / (len(a) * len(a[0]))
for lo, hi in ((0, 0.05), (0.05, 0.2), (0.2, 1.01)):
    sel = [r for r in same if lo <= changed(r[0]) < hi]
    if sel:
        g = sum(r[1] for r in sel); qs = [q.get(r[0].rsplit("_", 1)[0]) for r in sel]
        print(f"  same-shape, {int(lo*100):2d}-{int(min(hi,1)*100):3d}% cells changed: {len(sel):3d} outputs | NVARC generated {100*g/len(sel):3.0f}% | Qwen-xhigh {100*sum(1 for x in qs if x)/len(qs):3.0f}%")
