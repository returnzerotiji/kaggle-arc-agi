"""Pre-register the E2b task sample (seeded, independent of results) and its baselines."""
import json, os, random, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, sys.argv[1])
from rerank_candidates import load_run, as_grid, kgmon
data, runA, runB, qtxt, rok_path = sys.argv[2:7]
ch = json.load(open(os.path.join(data, "arc-agi_evaluation_challenges.json")))
sol = json.load(open(os.path.join(data, "arc-agi_evaluation_solutions.json")))
sample = sorted(random.Random(20261018).sample(sorted(ch), 24))
lines = [l.strip() for l in open(qtxt, encoding="utf-8")]
st = lines.index("ARC-AGI-2 Public Eval"); q = {}
for i in range(st, lines.index("ARC-AGI-1 Public Eval")):
    if re.fullmatch(r"[0-9a-f]{8}", lines[i]):
        m = [x for x in lines[i + 1:i + 12] if x in ("✓", "✗")][:4]
        if len(m) == 4: q[lines[i]] = m[0] == "✓"
runs = [load_run(p)[0] for p in (runA, runB)]; rok = json.load(open(rok_path))
def nv(j, t):
    n = len(ch[t]["test"]); s = 0
    for i in range(n):
        a = as_grid(sol[t][i]); k = f"{t}_{i}"
        if j < 2:
            r = runs[j]; s += k in r and a in sorted(r[k], key=lambda g: kgmon(r[k][g]), reverse=True)[:2]
        else:
            s += a in (as_grid(rok[t][i]["attempt_1"]), as_grid(rok[t][i]["attempt_2"]))
    return s / n
outs = sum(len(ch[t]["test"]) for t in sample)
nv_rates = [100 * sum(nv(j, t) for t in sample) / len(sample) for j in range(3)]
qx = 100 * sum(q[t] for t in sample) / len(sample)
union = [100 * sum(max(nv(j, t), q[t]) for t in sample) / len(sample) for j in range(3)]
print(json.dumps({"seed": 20261018, "tasks": sample, "n_tasks": len(sample), "n_outputs": outs}))
print(f"NVARC official on sample (runs A/B/rokaiya): {', '.join(f'{x:.1f}' for x in nv_rates)}")
print(f"ARC Prize Qwen3.8 xhigh pass@2 on sample: {qx:.1f}  | union with NVARC: {', '.join(f'{x:.1f}' for x in union)}")
print(f"population: NVARC {100*sum(nv(0,t) for t in ch)/120:.1f}/{100*sum(nv(1,t) for t in ch)/120:.1f}/{100*sum(nv(2,t) for t in ch)/120:.1f}, Qwen xhigh {100*sum(q.values())/120:.1f}")
