"""D2 near-miss repair analysis on candidate dumps (CPU). Prints examples, confidence-proxy AUC, repair yields."""
import json, os, sys, statistics
from collections import defaultdict
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, sys.argv[1])
from rerank_candidates import load_run, as_grid, kgmon
data = sys.argv[2]; run_paths = sys.argv[3:5]
ch = json.load(open(os.path.join(data, "arc-agi_evaluation_challenges.json")))
sol = json.load(open(os.path.join(data, "arc-agi_evaluation_solutions.json")))
def truth(k): t, i = k.rsplit("_", 1); return as_grid(sol[t][int(i)])
def task(k): return ch[k.rsplit("_", 1)[0]]
def shape(g): return (len(g), len(g[0]))
def diff(a, b): return [(r, c) for r in range(len(a)) for c in range(len(a[0])) if a[r][c] != b[r][c]]
def show(g, marks=()):
    return "\n".join("      " + "".join(("*" if (r, c) in marks else " ") + str(v) for c, v in enumerate(row)) for r, row in enumerate(g))

# symmetry invariants
SYM = {
    "lr": lambda g: tuple(tuple(reversed(r)) for r in g),
    "ud": lambda g: tuple(reversed(g)),
    "rot180": lambda g: tuple(tuple(reversed(r)) for r in reversed(g)),
    "transpose": lambda g: tuple(zip(*g)),
}
def invariants(t):
    outs = [as_grid(p["output"]) for p in t["train"]]
    inv = [n for n, f in SYM.items() if all(f(o) == o for o in outs)]
    pal = set(v for o in outs for r in o for v in r)
    return inv, pal

for path in run_paths:
    run, _ = load_run(path)
    name = os.path.basename(os.path.dirname(path))
    print(f"\n================ {name}")
    auc_pairs = []; examples = 0
    rep = {"consensus_correct_new": 0, "sym_correct_new": 0, "nearmiss": 0}
    paired = {"cons": [0, 0], "sym": [0, 0]}
    inv_detect = [0, 0]
    for k, cands in run.items():
        a = truth(k)
        order = sorted(cands, key=lambda g: kgmon(cands[g]), reverse=True)
        top2 = order[:2]; base_ok = a in top2
        same = [g for g in cands if shape(g) == shape(a)]
        # per-cell weighted votes over same-shape-as-top1 candidates (weights = occurrences)
        top1 = order[0]
        pool = [g for g in cands if shape(g) == shape(top1)]
        H, W = shape(top1)
        votes = [[defaultdict(float) for _ in range(W)] for _ in range(H)]
        for g in pool:
            w = len(cands[g]["beams"])
            for r in range(H):
                for c in range(W):
                    votes[r][c][g[r][c]] += w
        consensus = tuple(tuple(max(votes[r][c], key=votes[r][c].get) for c in range(W)) for r in range(H))
        agree = [[votes[r][c][top1[r][c]] / sum(votes[r][c].values()) for c in range(W)] for r in range(H)]
        # symmetry repair of top1 using agreement: for each symmetric pair keep the value with higher agreement
        inv, pal = invariants(task(k))
        sym_fix = None
        if inv:
            f = SYM[inv[0]]
            img = [list(r) for r in top1]
            mirror = f(tuple(tuple((r, c) for c in range(W)) for r in range(H)))
            if shape(mirror) == (H, W):
                for r in range(H):
                    for c in range(W):
                        r2, c2 = mirror[r][c]
                        if agree[r2][c2] > agree[r][c]: img[r][c] = top1[r2][c2]
                sym_fix = tuple(tuple(x) for x in img)
        # near-miss stats on top1 (same shape as truth, 1..10 wrong cells)
        if shape(top1) == shape(a) and a != top1:
            wrong = set(diff(top1, a))
            if 1 <= len(wrong) <= 10:
                rep["nearmiss"] += 1
                for r in range(H):
                    for c in range(W):
                        auc_pairs.append((agree[r][c], (r, c) in wrong))
                if examples < 3:
                    examples += 1
                    print(f"\n  near-miss example {k}: {H}x{W}, {len(wrong)} wrong cells; agreement at wrong cells "
                          f"{[round(agree[r][c], 2) for r, c in sorted(wrong)]}; median agreement elsewhere "
                          f"{statistics.median(agree[r][c] for r in range(H) for c in range(W) if (r, c) not in wrong):.2f}")
                    if H * W <= 400:
                        print("    candidate (wrong cells starred):\n" + show(top1, wrong))
                        print("    truth:\n" + show(a))
                viol_truth = [n for n in inv if SYM[n](a) != a]; viol_cand = [n for n in inv if SYM[n](top1) != top1]
                inv_detect[0] += 1; inv_detect[1] += bool(viol_cand and not viol_truth)
        if not base_ok and consensus == a: rep["consensus_correct_new"] += 1
        if not base_ok and sym_fix == a: rep["sym_correct_new"] += 1
        # paired: put repair in attempt_2 when it is new
        for nm, fix in (("cons", consensus), ("sym", sym_fix)):
            if fix is None or fix in top2: continue
            new = [top2[0], fix]
            ok = a in new
            if ok and not base_ok: paired[nm][0] += 1
            if base_ok and not ok: paired[nm][1] += 1
    # AUC: probability a random wrong cell has lower agreement than a random right cell
    wrong_s = [s for s, w in auc_pairs if w]; right_s = [s for s, w in auc_pairs if not w]
    import bisect
    right_sorted = sorted(right_s)
    auc = sum(len(right_sorted) - bisect.bisect_right(right_sorted, s) + 0.5 * (bisect.bisect_right(right_sorted, s) - bisect.bisect_left(right_sorted, s)) for s in wrong_s) / max(1, len(wrong_s) * len(right_s))
    print(f"\n  top-1 near-misses (1-10 wrong cells): {rep['nearmiss']}; AUC(lower agreement => wrong cell) = {auc:.3f} "
          f"over {len(wrong_s)} wrong / {len(right_s)} right cells; wrong cells with agreement == 1.0: "
          f"{sum(1 for s in wrong_s if s >= 0.999)}/{len(wrong_s)}")
    print(f"  per-cell consensus grid correct where kgmon top-2 was not: {rep['consensus_correct_new']}; "
          f"symmetry repair correct where top-2 was not: {rep['sym_correct_new']}")
    print(f"  paired (repair as attempt_2): consensus +{paired['cons'][0]}/-{paired['cons'][1]}, symmetry +{paired['sym'][0]}/-{paired['sym'][1]}")
    print(f"  train-output symmetry invariants detect the near-miss (cand violates, truth satisfies): {inv_detect[1]}/{inv_detect[0]}")
