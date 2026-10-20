"""Supplementary CPU analysis on candidate dumps: discordance between runs, single-candidate outputs, calibration."""
import json, os, sys, statistics
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, sys.argv[1])
from rerank_candidates import load_run, evaluate, kgmon, as_grid, task_metric
data_dir = sys.argv[2]
runs = {os.path.basename(os.path.dirname(p.rstrip("/\\"))) if p.endswith("inference_outputs") else os.path.basename(p): p for p in sys.argv[3:]}
ch = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_challenges.json")))
sol = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_solutions.json")))
def answer(key):
    t, i = key.rsplit("_", 1); return as_grid(sol[t][int(i)])
loaded, solved = {}, {}
for name, path in runs.items():
    loaded[name], _ = load_run(path)
    solved[name] = evaluate(loaded[name], "kgmon", ch, sol)
    print(f"{name}: kgmon {sum(solved[name].values())} outputs, official {task_metric(solved[name], ch):.2f}%")
# rokaiya submission (no candidates) for discordance
sub = json.load(open(os.path.join(sys.argv[1], "..", "reference", "rokaiya-output", "submission.json")))
rok = {f"{t}_{i}": (as_grid(sub[t][i]["attempt_1"]) == answer(f"{t}_{i}") or as_grid(sub[t][i]["attempt_2"]) == answer(f"{t}_{i}")) for t in ch for i in range(len(ch[t]["test"]))}
solved["rokaiya(sub)"] = rok
names = list(solved)
print("\nPairwise discordance (outputs solved by exactly one of the two runs):")
for a in range(len(names)):
    for b in range(a + 1, len(names)):
        A, B = solved[names[a]], solved[names[b]]
        both = sum(A[k] and B[k] for k in A); only_a = sum(A[k] and not B[k] for k in A); only_b = sum(B[k] and not A[k] for k in A)
        print(f"  {names[a]} vs {names[b]}: both {both}, only first {only_a}, only second {only_b}")
union = {k: any(solved[n][k] for n in names) for k in rok}
print(f"  union of all {len(names)} runs: {sum(union.values())} outputs, official {task_metric(union, ch):.2f}%")
# single-candidate outputs and calibration (kgmon winner's vote share)
for name, run in loaded.items():
    singles = [k for k, c in run.items() if len(c) == 1]
    single_correct = sum(answer(k) in run[k] for k in singles)
    missing = sum(1 for t in ch for i in range(len(ch[t]["test"])) if f"{t}_{i}" not in run)
    print(f"\n{name}: outputs with NO candidate {missing}; with exactly 1 distinct grid {len(singles)} (correct {single_correct})")
    buckets = {}
    for k, c in run.items():
        order = sorted(c, key=lambda g: kgmon(c[g]), reverse=True)
        total = sum(len(e["beams"]) for e in c.values())
        share = len(c[order[0]]["beams"]) / total
        b = min(int(share * 4), 3)
        hit1 = order[0] == answer(k); hit2 = answer(k) in order[:2]
        x = buckets.setdefault(b, [0, 0, 0]); x[0] += 1; x[1] += hit1; x[2] += hit2
    for b in sorted(buckets):
        n, h1, h2 = buckets[b]
        print(f"   top-candidate vote share {b*25:>3d}-{b*25+25:<3d}%: {n:3d} outputs, attempt_1 correct {h1} ({100*h1/n:.0f}%), top-2 correct {h2} ({100*h2/n:.0f}%)")
