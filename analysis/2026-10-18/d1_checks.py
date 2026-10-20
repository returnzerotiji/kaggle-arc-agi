"""D1 checks: cross-validated routing threshold, NVARC-Qwen complementarity, runtime projection."""
import json, os, re, sys, math
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, sys.argv[1])
from rerank_candidates import load_run, as_grid, kgmon
data, runA, runB, qtxt, rok_path = sys.argv[2:7]
ch = json.load(open(os.path.join(data, "arc-agi_evaluation_challenges.json")))
sol = json.load(open(os.path.join(data, "arc-agi_evaluation_solutions.json")))
lines = [l.strip() for l in open(qtxt, encoding="utf-8")]
st = lines.index("ARC-AGI-2 Public Eval"); q = {}
for i in range(st, lines.index("ARC-AGI-1 Public Eval")):
    if re.fullmatch(r"[0-9a-f]{8}", lines[i]):
        m = [x for x in lines[i + 1:i + 12] if x in ("✓", "✗")][:4]
        if len(m) == 4: q[lines[i]] = {"xhigh": m[0] == "✓", "medium": m[1] == "✓", "low": m[2] == "✓"}
runs = [load_run(p)[0] for p in (runA, runB)]
rok = json.load(open(rok_path))
def nv_task(j, t):
    n = len(ch[t]["test"]); s = 0
    for i in range(n):
        a = as_grid(sol[t][i]); k = f"{t}_{i}"
        if j < 2:
            r = runs[j]
            if k in r: s += a in sorted(r[k], key=lambda g: kgmon(r[k][g]), reverse=True)[:2]
        else:
            s += a in (as_grid(rok[t][i]["attempt_1"]), as_grid(rok[t][i]["attempt_2"]))
    return s / n
nv = {t: [nv_task(j, t) for j in range(3)] for t in ch}
cells = lambda g: len(g) * len(g[0])
size = {t: max(cells(p["output"]) for p in ch[t]["train"]) for t in ch}
# (b) complementarity: phi between NVARC (task fully solved in >=2 of 3 runs) and Qwen xhigh
nvb = {t: sum(x == 1.0 for x in nv[t]) >= 2 for t in ch}
a = sum(nvb[t] and q[t]["xhigh"] for t in ch); b = sum(nvb[t] and not q[t]["xhigh"] for t in ch)
c = sum((not nvb[t]) and q[t]["xhigh"] for t in ch); d = sum((not nvb[t]) and not q[t]["xhigh"] for t in ch)
phi = (a * d - b * c) / math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
print(f"complementarity (eval, task level): both {a}, NVARC only {b}, Qwen-xhigh only {c}, neither {d}; phi = {phi:.2f}")
# (a) 2-fold CV of the routing threshold: folds by first hex digit (<8 vs >=8), thresholds from a fixed grid
grid = [36, 64, 100, 144, 225, 400, 900]
def routed_gain(tasks, thr, j):
    return sum((q[t]["xhigh"] - nv[t][j]) for t in tasks if size[t] <= thr)
folds = [[t for t in ch if int(t[0], 16) < 8], [t for t in ch if int(t[0], 16) >= 8]]
for j, name in enumerate(("run A", "run B", "rokaiya")):
    out = []
    for f in (0, 1):
        train, test = folds[f], folds[1 - f]
        best = max(grid, key=lambda thr: routed_gain(train, thr, j))
        out.append((best, routed_gain(test, best, j), len(test)))
    total = sum(g for _, g, _ in out)
    print(f"  {name}: thresholds picked on one fold {[o[0] for o in out]}; out-of-fold routed gain {total:+.1f} tasks of 120 "
          f"= {100 * total / 120:+.1f} pts (official metric, assumes ARC-Prize pass@2 xhigh accuracy)")
# (c) runtime: ARC Prize cost -> tokens; E1 throughput; routed share
for thr in (100, 150, 225):
    routed = [t for t in ch if size[t] <= thr]
    outs = sum(len(ch[t]["test"]) for t in routed)
    share_t, share_o = len(routed) / 120, outs / 172
    hidden_outputs = share_o * 172 * 2   # hidden ~240 tasks, eval-like outputs per task assumed
    for tok, tps in ((64_000, 400), (87_000, 400), (64_000, 600)):
        hrs = hidden_outputs * tok / tps / 3600
        freed = share_t * 240 * 620 / 4 / 3600 + 0.9
        print(f"  thr<={thr}: {len(routed)} eval tasks ({outs} outputs) -> hidden ~{hidden_outputs:.0f} outputs; "
              f"1 sample x {tok//1000}k tok @ {tps} tok/s = {hrs:.1f} h vs freed NVARC time + slack {freed:.1f} h")
