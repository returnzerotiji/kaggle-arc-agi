import json, os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, sys.argv[1])
from rerank_candidates import load_run, as_grid, kgmon
data_dir = sys.argv[2]
ch = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_challenges.json")))
sol = json.load(open(os.path.join(data_dir, "arc-agi_evaluation_solutions.json")))
for path in sys.argv[3:]:
    run, _ = load_run(path)
    counts = {"<=3": [0, 0, 0], "4-10": [0, 0, 0]}   # [any rank, kgmon top-1, kgmon top-2]
    unsolved_with_cands = 0
    for t, task in ch.items():
        for i in range(len(task["test"])):
            k = f"{t}_{i}"; a = as_grid(sol[t][i])
            if k not in run or a in run[k]: continue
            unsolved_with_cands += 1
            order = sorted(run[k], key=lambda g: kgmon(run[k][g]), reverse=True)
            def dist(g):
                if len(g) != len(a) or len(g[0]) != len(a[0]): return None
                return sum(x != y for ra, rb in zip(g, a) for x, y in zip(ra, rb))
            ds = [dist(g) for g in order]
            best = min((d for d in ds if d is not None), default=None)
            if best is None: continue
            b = "<=3" if best <= 3 else "4-10" if best <= 10 else None
            if b is None: continue
            counts[b][0] += 1
            counts[b][1] += ds[0] is not None and ds[0] <= (3 if b == "<=3" else 10)
            counts[b][2] += any(d is not None and d <= (3 if b == "<=3" else 10) for d in ds[:2])
    name = os.path.basename(os.path.dirname(path))
    print(f"{name}: outputs with candidates but answer never generated: {unsolved_with_cands}")
    for b, (n, t1, t2) in counts.items():
        print(f"   best candidate within {b} cells: {n} outputs; that near-miss is kgmon top-1 in {t1}, in top-2 in {t2}")
