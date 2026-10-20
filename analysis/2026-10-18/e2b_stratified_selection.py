"""Pre-register E2b: 12 tasks NVARC solves (fully, in >=2 of 3 runs) + 12 it does not; seeded draws within strata."""
import json, os, random, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, sys.argv[1])
from rerank_candidates import load_run, as_grid, kgmon
data, runA, runB, qtxt, rok_path = sys.argv[2:7]
ch = json.load(open(os.path.join(data, "arc-agi_evaluation_challenges.json")))
sol = json.load(open(os.path.join(data, "arc-agi_evaluation_solutions.json")))
lines = [l.strip() for l in open(qtxt, encoding="utf-8")]
st, en = lines.index("ARC-AGI-2 Public Eval"), lines.index("ARC-AGI-1 Public Eval"); q = {}
for i in range(st, en):
    if re.fullmatch(r"[0-9a-f]{8}", lines[i]):
        m = [x for x in lines[i + 1:i + 12] if x in ("✓", "✗")][:4]
        if len(m) == 4: q[lines[i]] = m[0] == "✓"
runs = [load_run(p)[0] for p in (runA, runB)]; rok = json.load(open(rok_path))
def nv(j, t):
    n = len(ch[t]["test"]); s = 0
    for i in range(n):
        a = as_grid(sol[t][i]); k = f"{t}_{i}"
        if j < 2: r = runs[j]; s += k in r and a in sorted(r[k], key=lambda g: kgmon(r[k][g]), reverse=True)[:2]
        else: s += a in (as_grid(rok[t][i]["attempt_1"]), as_grid(rok[t][i]["attempt_2"]))
    return s / n
solved = sorted(t for t in ch if sum(nv(j, t) == 1.0 for j in range(3)) >= 2)
unsolved = sorted(t for t in ch if t not in solved)
rng = random.Random(20261018)
pick_s, pick_u = sorted(rng.sample(solved, 12)), sorted(rng.sample(unsolved, 12))
for name, pop, pick in (("NVARC-solved", solved, pick_s), ("NVARC-unsolved", unsolved, pick_u)):
    outs = sum(len(ch[t]["test"]) for t in pick)
    print(f"{name}: population {len(pop)} tasks, Qwen xhigh pass@2 (ARC Prize) {100*sum(q[t] for t in pop)/len(pop):.0f}% | "
          f"sample 12 tasks / {outs} outputs, Qwen xhigh on sample {100*sum(q[t] for t in pick)/12:.0f}%")
print(json.dumps({"seed": 20261018, "nvarc_solved": pick_s, "nvarc_unsolved": pick_u}))
