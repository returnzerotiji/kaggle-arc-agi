"""Pre-register E2b strata: (ARC Prize Qwen xhigh solved?) x (NVARC solved in >=2/3 runs?), seeded draws per stratum."""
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
nvs = {t: sum(nv(j, t) == 1.0 for j in range(3)) >= 2 for t in ch}
strata = {"qwen_only": [t for t in ch if q[t] and not nvs[t]], "both": [t for t in ch if q[t] and nvs[t]],
          "nvarc_only": [t for t in ch if not q[t] and nvs[t]], "neither": [t for t in ch if not q[t] and not nvs[t]]}
sizes = {"qwen_only": 12, "both": 6, "nvarc_only": 6, "neither": 8}
rng = random.Random(20261018); design = {}
for name in ("qwen_only", "both", "nvarc_only", "neither"):
    design[name] = sorted(rng.sample(sorted(strata[name]), sizes[name]))
tasks = [t for v in design.values() for t in v]
outs = sum(len(ch[t]["test"]) for t in tasks)
for name, v in design.items():
    print(f"{name:10s} population {len(strata[name]):3d} | drawn {len(v):2d} | outputs {sum(len(ch[t]['test']) for t in v)}")
print(f"total {len(tasks)} tasks, {outs} outputs; tokens at 64k cap <= {outs*64}k")
json.dump({"seed": 20261018, "population_counts": {k: len(v) for k, v in strata.items()}, "design": design},
          open(sys.argv[7], "w"), indent=1)
print(json.dumps(design))
