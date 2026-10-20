"""Score icecuber answers (top-2 by its score) against eval solutions; compare with NVARC runs."""
import glob, json, os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
build, depth, tools, data = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sys.path.insert(0, tools)
from rerank_candidates import load_run, as_grid, kgmon
sol = json.load(open(os.path.join(data, "arc-agi_evaluation_solutions.json")))
ch = json.load(open(os.path.join(data, "arc-agi_evaluation_challenges.json")))
ice = {}
for path in glob.glob(os.path.join(build, "output", f"answer_*_{depth}.csv")):
    lines = open(path).read().strip().split("\n")
    key = lines[0].strip()
    answers = []
    for l in lines[1:]:
        grid_part, score = l.rsplit(" ", 1)
        rows = [r for r in grid_part.strip("|").split("|") if r]
        answers.append((float(score), tuple(tuple(int(c) for c in r) for r in rows)))
    answers.sort(key=lambda x: -x[0])
    ice[key] = answers
solved = {}
for key, answers in ice.items():
    t, i = key.rsplit("_", 1)
    truth = as_grid(sol[t][int(i)])
    top2 = [g for s, g in answers if s >= 0][:2]
    solved[key] = truth in top2
nv = []
for p in sys.argv[5:7]:
    run, _ = load_run(p)
    nv.append({k: as_grid(sol[k.rsplit('_',1)[0]][int(k.rsplit('_',1)[1])]) in sorted(run[k], key=lambda g: kgmon(run[k][g]), reverse=True)[:2] for k in run})
rok = json.load(open(sys.argv[7]))
nv.append({f"{t}_{i}": as_grid(sol[t][i]) in (as_grid(rok[t][i]["attempt_1"]), as_grid(rok[t][i]["attempt_2"])) for t in ch for i in range(len(ch[t]["test"]))})
hits = sorted(k for k, v in solved.items() if v)
print(f"icecuber depth {depth}: {len(ice)} outputs answered; correct in top-2: {len(hits)} -> {hits}")
for k in hits:
    print(f"   {k}: NVARC solved in runs A/B/rokaiya = {[bool(n.get(k)) for n in nv]}")
unique = [k for k in hits if not any(n.get(k) for n in nv)]
print("solved by icecuber but by none of 3 NVARC runs:", unique)
