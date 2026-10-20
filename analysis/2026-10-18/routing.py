"""Task-level routing analysis: predict 'small output' from TRAIN pairs only; compare NVARC runs vs Qwen3.8 (ARC Prize table)."""
import json, os, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, sys.argv[1])
from rerank_candidates import load_run, as_grid, kgmon
data_dir = sys.argv[2]; run_paths = sys.argv[3:5]; qwen_txt = sys.argv[5]; rok_sub = sys.argv[6]
ch = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_challenges.json")))
sol = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_solutions.json")))
lines = [l.strip() for l in open(qwen_txt, encoding="utf-8")]
start = lines.index("ARC-AGI-2 Public Eval"); q = {}
for i in range(start, lines.index("ARC-AGI-1 Public Eval")):
    if re.fullmatch(r"[0-9a-f]{8}", lines[i]):
        marks = [m for m in lines[i + 1:i + 12] if m in ("✓", "✗")][:4]
        if len(marks) == 4: q[lines[i]] = dict(zip(("xhigh", "medium", "low", "none"), [m == "✓" for m in marks]))
runs = [load_run(p)[0] for p in run_paths]
sub = json.load(open(rok_sub))
def task_score_run(run, t):
    s = 0
    for i in range(len(ch[t]["test"])):
        k = f"{t}_{i}"; a = as_grid(sol[t][i])
        if k in run:
            top = sorted(run[k], key=lambda g: kgmon(run[k][g]), reverse=True)[:2]
            s += a in top
    return s / len(ch[t]["test"])
def task_score_sub(t):
    return sum(as_grid(sol[t][i]) in (as_grid(sub[t][i]["attempt_1"]), as_grid(sub[t][i]["attempt_2"])) for i in range(len(ch[t]["test"]))) / len(ch[t]["test"])
nv = {t: [task_score_run(r, t) for r in runs] + [task_score_sub(t)] for t in ch}
cells = lambda g: len(g) * len(g[0])
for thr in (100, 150, 225, 400):
    small = [t for t in ch if max(cells(p["output"]) for p in ch[t]["train"]) <= thr]
    big = [t for t in ch if t not in small]
    def mean(xs): return sum(xs) / len(xs) if xs else 0
    nv_small = [mean([nv[t][j] for t in small]) for j in range(3)]
    qx = mean([q[t]["xhigh"] for t in small]); ql = mean([q[t]["low"] for t in small])
    # routed system: Qwen-xhigh on small tasks (task solved -> 1), NVARC (run j) elsewhere; official metric over 120 tasks
    routed = [100 * (sum(q[t]["xhigh"] for t in small) + sum(nv[t][j] for t in big)) / 120 for j in range(3)]
    base = [100 * sum(nv[t][j] for t in ch) / 120 for j in range(3)]
    union_small = [mean([max(nv[t][j], q[t]["xhigh"]) for t in small]) for j in range(3)]
    in_cells = [sum(cells(p["input"]) + cells(p["output"]) for p in ch[t]["train"]) + sum(cells(x["input"]) for x in ch[t]["test"]) for t in small]
    print(f"rule: max train-output cells <= {thr}: {len(small):3d}/120 tasks | NVARC task-solve on them (3 runs) "
          f"{', '.join(f'{100*x:.0f}%' for x in nv_small)} | Qwen xhigh {100*qx:.0f}%, low {100*ql:.0f}% | "
          f"median prompt cells {sorted(in_cells)[len(in_cells)//2] if in_cells else 0}")
    print(f"      official score: NVARC alone {', '.join(f'{x:.1f}' for x in base)} -> routed (Qwen-xhigh on these) {', '.join(f'{x:.1f}' for x in routed)}")
