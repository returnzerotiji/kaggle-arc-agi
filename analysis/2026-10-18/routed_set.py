import json, os, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, sys.argv[1])
from rerank_candidates import load_run, as_grid, kgmon
data_dir = sys.argv[2]; runs = [load_run(p)[0] for p in sys.argv[3:5]]; qwen_txt = sys.argv[5]
ch = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_challenges.json")))
sol = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_solutions.json")))
lines = [l.strip() for l in open(qwen_txt, encoding="utf-8")]
start = lines.index("ARC-AGI-2 Public Eval"); q = {}
for i in range(start, lines.index("ARC-AGI-1 Public Eval")):
    if re.fullmatch(r"[0-9a-f]{8}", lines[i]):
        m = [x for x in lines[i + 1:i + 12] if x in ("✓", "✗")][:4]
        if len(m) == 4: q[lines[i]] = "".join("X" if x == "✓" else "." for x in m)
cells = lambda g: len(g) * len(g[0])
rows = []
for t, task in ch.items():
    mo = max(cells(p["output"]) for p in task["train"])
    if mo > 150: continue
    nv = []
    for r in runs:
        s = 0
        for i in range(len(task["test"])):
            k = f"{t}_{i}"
            if k in r: s += as_grid(sol[t][i]) in sorted(r[k], key=lambda g: kgmon(r[k][g]), reverse=True)[:2]
        nv.append(f"{s}/{len(task['test'])}")
    prompt_cells = sum(cells(p["input"]) + cells(p["output"]) for p in task["train"]) + sum(cells(x["input"]) for x in task["test"])
    rows.append((mo, t, len(task["test"]), prompt_cells, q.get(t, "????"), nv))
rows.sort()
print("max_train_out | task | outputs | prompt cells | Qwen X/M/L/N (ARC Prize) | NVARC kgmon run A, run B")
for mo, t, n, pc, qq, nv in rows:
    print(f"{mo:5d} | {t} | {n} | {pc:5d} | {qq} | {', '.join(nv)}{'   <- primary set (<=100)' if mo <= 100 else ''}")
print("primary set tasks:", sum(1 for r in rows if r[0] <= 100), "outputs:", sum(r[2] for r in rows if r[0] <= 100))
