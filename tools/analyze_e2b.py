"""Turn E2b's raw results into the amended decision (notes/e2b_qwen_budget_curve.md, plan v2).

Usage:
  python tools/analyze_e2b.py <results.json> [<more results.json> ...]   # Wave 2 (+ Wave 1 canary) results
  python tools/analyze_e2b.py --plan                                        # time-fit table before any E2b data
Options: --design analysis/2026-10-18/e2b_design.json --per-output analysis/2026-10-18/nvarc_eval_per_output.json

Every hybrid rule is realizable at test time: NVARC's attempt_1 always stays, Qwen can only take attempt_2, and
Qwen's slot falls back to NVARC's attempt_2 when Qwen has no grid or repeats attempt_1. Scores use the official
metric (per task, the fraction of its outputs solved). Everything is measured on the public evaluation set
(contaminated for NVARC, possibly seen by Qwen): compare options with it, do not read it as a hidden-set score.
"""
import argparse
import json
import math
import statistics

HIDDEN_OUTPUTS = 343          # 240 hidden tasks x 172/120 outputs per task (eval ratio; assumption)
NVARC_FULL_HOURS = 10.5       # NVARC-family hidden runs: median 10 h 52 m incl. setup (arc3.huikang.dev)
TIME_LIMIT_HOURS = 10.5       # pre-registered: a plan must fit in 10.5 h of the 12 h limit
QWEN_SETUP_HOURS = 0.25       # E1: install 3.4 min + server start 7.3 min, plus margin
# NVARC at reduced cost: (fraction of full runtime, eval-score change in points, evidence)
NVARC_OPTIONS = [(1.0, 0.0, "full NVARC"),
                 (0.65, -1.3, "8 of 16 views (view-budget simulation on 2 public dumps: -1.3 pts mean)"),
                 (0.5, -1.3, "8 views + 64 TTT sequences (TTT cut unmeasured: optimistic)")]
TAUS = (0.15, 0.2, 0.25, 0.4, 0.5)   # 0.25 / 0.5 fixed 2026-10-18, 0.4 then 0.15 / 0.2 added the same day; all
                                     # before any Qwen result (more thresholds = more selection: see the caveat)
NET_GAIN_PTS = 2.0            # amended criterion (d): judgment call, approved separately
Z_ONE_SIDED_80 = 0.8416
RUNS = ("defiaudit", "immu4989", "rokaiya")
GATED_RUNS = ("defiaudit", "immu4989")      # the runs with vote shares and candidate pools
STRATA = ("qwen_only", "both", "nvarc_only", "neither")
QWEN_STRATA = ("qwen_only", "both")         # tasks ARC Prize's Qwen3.8 xhigh solved
# --plan: aggregate decode tok/s on 4xL4 (E1 measured 418-461 at 16 running, 5-25k context; others estimated
# from the capacity arithmetic in notes/e2b_qwen_budget_curve.md, to be replaced by Wave 1's measurements)
PLAN_SCENARIOS = {"fp8_mtp (E1, 16 running)": 420, "fp8_mtp (20 running, est.)": 500,
                  "bf16_mtp (~10-14 running, est.)": 250, "bf16 no MTP (est.)": 115}
PLAN_ANSWER_TOKENS = 1000     # --plan: assume every trace reaches the budget, then ~1k answer tokens


def grid_key(grid):
    return None if grid is None else json.dumps(grid, separators=(",", ":"))


def answer_at(record, budget):
    """(correct, grid) if thinking were limited to `budget` tokens, (None, None) if unknown. Same rule as the
    kernel: the natural answer if its reasoning fits the budget, otherwise the forced answer at that budget."""
    reasoning = record.get("reasoning_tokens")
    if record.get("natural_parsed"):
        if reasoning is not None and reasoning <= budget:
            return record.get("natural_correct"), record.get("natural_grid")
        if reasoning is None and (record.get("completion_tokens") or 0) <= budget:    # no forcing: whole trace fits
            return record.get("natural_correct"), record.get("natural_grid")
    forced = record.get("forced", {})
    keys = [str(budget)]
    if reasoning is not None and reasoning <= budget:
        keys.append(str(reasoning))
    for key in keys:
        entry = forced.get(key)
        if entry and "error" not in entry:
            return entry.get("correct"), entry.get("grid")
    return None, None


def tokens_at(record, budget):
    """Decode tokens this output costs with thinking limited to `budget` (reasoning used + answer)."""
    reasoning = record.get("reasoning_tokens")
    if reasoning is None:
        return record.get("completion_tokens")
    if record.get("natural_parsed") and reasoning <= budget:
        return record.get("completion_tokens") or reasoning
    forced = record.get("forced", {}).get(str(budget)) or record.get("forced", {}).get(str(reasoning)) or {}
    return min(reasoning, budget) + (forced.get("answer_tokens") or 0)


def attempted(record):
    """Qwen actually produced a trace (not an infrastructure failure, not skipped at the deadline)."""
    return "finish_reason" in record and not record.get("infra") and not record.get("skipped")


def load_records(result_files):
    """xhigh records keyed by (task, test_index, attempt); a later file replaces an earlier one."""
    records, summaries = {}, []
    for path in result_files:
        results = json.load(open(path))
        summaries.append(results.get("summary", {}))
        for record in results.get("requests", []):
            if record.get("effort", "xhigh") != "xhigh":
                continue
            records[(record["task"], record["test_index"], record.get("attempt", 0))] = record
    return records, summaries


def qwen_answers(records, design_outputs, budget, retry_policy=False):
    """{output_key: (correct, grid)} at `budget`; retry_policy uses the retry's answer when the first has no grid."""
    answers = {}
    for key, (task, index) in design_outputs.items():
        first = records.get((task, index, 0))
        correct, grid = answer_at(first, budget) if first and attempted(first) else (None, None)
        retry = records.get((task, index, 1))
        if retry_policy and grid is None and retry and attempted(retry):
            correct, grid = answer_at(retry, budget)
        answers[key] = (correct, grid)
    return answers


def hybrid_hit(rule, nv, qwen_correct, qwen_grid, routed):
    """Is this output solved by NVARC attempt_1 plus the rule's attempt_2?"""
    if rule == "nvarc":
        return nv["a1"] or nv["a2"]
    if rule == "oracle":                       # not realizable: 3 grids
        return nv["a1"] or nv["a2"] or bool(qwen_correct)
    if nv["a1"]:
        return True
    q = grid_key(qwen_grid)
    usable = q is not None and q != grid_key(nv.get("g1"))
    if rule == "qa":                           # Qwen takes attempt_2 everywhere
        return bool(qwen_correct) if usable else nv["a2"]
    if rule == "qg":                           # Qwen takes attempt_2 only where NVARC's vote share < tau
        return (bool(qwen_correct) if usable else nv["a2"]) if routed else nv["a2"]
    if rule == "ag":                           # agreement: Qwen's grid in NVARC's pool at rank >= 2, else the gate
        in_pool = usable and q in {grid_key(c["grid"]) for c in nv.get("pool", [])[1:]}
        return bool(qwen_correct) if (in_pool or (routed and usable)) else nv["a2"]
    raise ValueError(rule)


def rule_names(run):
    names = [("nvarc", None), ("qa", None)]
    if run in GATED_RUNS:
        names += [(r, tau) for r in ("qg", "ag") for tau in TAUS]
    return names + [("oracle", None)]


def label(rule, tau):
    return rule if tau is None else f"{rule}<{tau}"


def exact_scores(per_output, sample, design, answers, run):
    """Exact official scores on the sampled tasks (unweighted and population-weighted) for every rule."""
    tasks, data = per_output["tasks"], per_output["runs"][run]
    population = design["population_counts"]
    n_population = sum(population.values())
    credit = {}
    for rule, tau in rule_names(run):
        per_task = {}
        for task in sample:
            routed = tau is not None and data["task_share"][task] < tau
            hits = [hybrid_hit(rule, data["outputs"][f"{task}_{i}"], *answers[f"{task}_{i}"], routed)
                    for i in range(tasks[task]["m"])]
            per_task[task] = sum(hits) / len(hits)
        credit[label(rule, tau)] = per_task
    out = {}
    for name, per_task in credit.items():
        weighted = sum(population[s] / n_population * statistics.mean(per_task[t] for t in design["design"][s])
                       for s in STRATA)
        wins = sum(per_task[t] > credit["nvarc"][t] for t in sample)
        losses = sum(per_task[t] < credit["nvarc"][t] for t in sample)
        out[name] = {"unweighted": 100 * statistics.mean(per_task.values()), "weighted": 100 * weighted,
                     "task_wins": wins, "task_losses": losses}
    return out


def wilson(successes, trials, z=Z_ONE_SIDED_80):
    if trials == 0:
        return 0.0, 0.0, 1.0
    p = successes / trials
    centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / (1 + z * z / trials)
    return p, max(0.0, centre - half), min(1.0, centre + half)


def qwen_rates(per_output, sample, answers, run, missing=()):
    """Rates estimated on the sampled outputs where Qwen ran: correct per stratum, no grid, duplicate of NVARC's
    attempt_1 (among wrong grids), and a match with another candidate in NVARC's pool (among the other wrong)."""
    tasks, data = per_output["tasks"], per_output["runs"][run]
    by_stratum = {s: [0, 0] for s in STRATA}
    none = wrong = dup = pooled = total = 0
    for task in sample:
        stratum = tasks[task]["stratum"]
        for i in range(tasks[task]["m"]):
            if f"{task}_{i}" in missing:
                continue
            correct, grid = answers[f"{task}_{i}"]
            nv = data["outputs"][f"{task}_{i}"]
            total += 1
            by_stratum[stratum][1] += 1
            if correct:
                by_stratum[stratum][0] += 1
            elif grid is None:
                none += 1
            else:
                wrong += 1
                q = grid_key(grid)
                if q == grid_key(nv.get("g1")):
                    dup += 1
                elif q in {grid_key(c["grid"]) for c in nv.get("pool", [])[1:]}:
                    pooled += 1
    rho = {s: wilson(*by_stratum[s]) for s in STRATA}
    return {"rho": rho, "counts": by_stratum, "nu": none / total if total else 0.0,
            "delta": dup / wrong if wrong else 0.0, "pi": pooled / (wrong - dup) if wrong - dup else 0.0,
            "outputs": total}


def model_score(per_output, run, rule, tau, rho, nu, delta, pi):
    """Expected official score on all 120 evaluation tasks: Qwen correct with probability rho[stratum] per output
    (0 outside the strata ARC Prize's Qwen solved: conservative), no grid with probability nu, a wrong grid equal to
    NVARC's attempt_1 with probability delta, matching another pool candidate with probability pi."""
    tasks, data = per_output["tasks"], per_output["runs"][run]
    total = 0.0
    for task, info in tasks.items():
        routed = tau is not None and data["task_share"][task] < tau
        p = rho.get(info["stratum"], 0.0)
        p_none = min(nu, 1.0 - p)
        p_wrong = max(0.0, 1.0 - p - p_none)
        credit = 0.0
        for i in range(info["m"]):
            nv = data["outputs"][f"{task}_{i}"]
            a2 = float(nv["a2"])
            if nv["a1"]:
                credit += 1.0
            elif rule == "nvarc":
                credit += a2
            elif rule == "qa" or (rule == "qg" and routed):
                credit += p + (p_none + p_wrong * delta) * a2
            elif rule == "qg":
                credit += a2
            elif rule == "ag":
                in_pool = nv.get("correct_rank") is not None and nv["correct_rank"] >= 2
                credit += (p * (1.0 if (in_pool or routed) else 0.0) + p_none * a2
                           + p_wrong * (delta * a2 + (1 - delta) * (1 - pi) * (0.0 if routed else a2)))
            else:
                raise ValueError(rule)
        total += credit / info["m"]
    return 100 * total / len(tasks)


def gate_fraction(per_output, tau):
    """Share of evaluation tasks the gate sends to Qwen (mean over the two runs with vote shares)."""
    return statistics.mean(sum(share < tau for share in per_output["runs"][run]["task_share"].values())
                           / len(per_output["tasks"]) for run in GATED_RUNS)


def qwen_fraction(per_output, rule, tau):
    """Share of hidden tasks Qwen must answer: the gate saves Qwen time, the agreement rule needs Qwen everywhere."""
    return gate_fraction(per_output, tau) if rule == "qg" else 1.0


def qwen_hours(tokens_per_output, tok_s, fraction, rollouts=1):
    return QWEN_SETUP_HOURS + fraction * HIDDEN_OUTPUTS * rollouts * tokens_per_output / tok_s / 3600


def fitting_option(tokens_per_output, tok_s, fraction, rollouts=1):
    """The least-cut NVARC option that fits with Qwen, or None."""
    for factor, cost, name in NVARC_OPTIONS:
        if factor * NVARC_FULL_HOURS + qwen_hours(tokens_per_output, tok_s, fraction, rollouts) <= TIME_LIMIT_HOURS:
            return factor, cost, name
    return None


def plan_table(per_output):
    """A10 before any E2b data: the largest thinking budget per output that fits, per rule, NVARC option and
    throughput scenario, assuming every trace reaches the budget (+1k answer tokens)."""
    rows = []
    for scenario, tok_s in PLAN_SCENARIOS.items():
        for rule, tau in [("qa", None)] + [("qg", tau) for tau in TAUS] + [("ag", TAUS[0])]:
            fraction = qwen_fraction(per_output, rule, tau)
            for factor, _, name in NVARC_OPTIONS:
                for rollouts in (1, 2):
                    spare = TIME_LIMIT_HOURS - factor * NVARC_FULL_HOURS - QWEN_SETUP_HOURS
                    tokens = spare * 3600 * tok_s / (fraction * HIDDEN_OUTPUTS * rollouts) if spare > 0 else 0
                    rows.append({"scenario": scenario, "rule": label(rule, tau), "qwen_task_share": round(fraction, 3),
                                 "nvarc": name, "rollouts": rollouts,
                                 "max_thinking_tokens": max(0, int(tokens - PLAN_ANSWER_TOKENS))})
    return rows


def infra_failures(records, summaries):
    classes = [s.get("failure_classes") for s in summaries if s.get("failure_classes")]
    if classes:
        return sum(len(c.get("infra", [])) for c in classes)
    return sum(1 for r in records.values() if r.get("error") and r.get("attempt", 0) == 0)


def analyze(result_files, design, per_output):
    records, summaries = load_records(result_files)
    budgets = sorted({b for s in summaries for b in s.get("budgets", [])}) or [8192, 16384, 24576, 32768, 49152]
    throughputs = [s.get("throughput", {}) for s in summaries]
    tok_s = next((t.get("median_tok_s_with_8plus_running") or t.get("overall_tok_s") for t in reversed(throughputs)
                  if t.get("median_tok_s_with_8plus_running") or t.get("overall_tok_s")), None)
    sample = [t for s in STRATA for t in design["design"][s]]
    outputs = {f"{t}_{i}": (t, i) for t in sample for i in range(per_output["tasks"][t]["m"])}
    missing = {key for key, (t, i) in outputs.items()
               if not (records.get((t, i, 0)) and attempted(records[(t, i, 0)]))}
    nvarc_120 = {run: model_score(per_output, run, "nvarc", None, {}, 0, 0, 0) for run in RUNS}
    report = {"budgets": {}, "nvarc_120": nvarc_120, "missing_outputs": sorted(missing),
              "infra_failures": infra_failures(records, summaries), "tok_s": tok_s,
              "gate_fraction_eval": {tau: gate_fraction(per_output, tau) for tau in TAUS}}
    candidates = []
    for budget in budgets:
        entry = {"policies": {}}
        for policy in ("pass1", "retry"):
            answers = qwen_answers(records, outputs, budget, retry_policy=(policy == "retry"))
            policy_entry = {"exact": {}, "rates": {}, "model": {}}
            for run in RUNS:
                policy_entry["exact"][run] = exact_scores(per_output, sample, design, answers, run)
                rates = qwen_rates(per_output, sample, answers, run, missing)
                policy_entry["rates"][run] = rates
                point = {s: rates["rho"][s][0] for s in QWEN_STRATA}
                low = {s: rates["rho"][s][1] for s in QWEN_STRATA}
                with_phi = {s: rates["rho"][s][0] for s in STRATA}
                policy_entry["model"][run] = {
                    label(rule, tau): {
                        "point": model_score(per_output, run, rule, tau, point, rates["nu"], rates["delta"], rates["pi"]),
                        "low": model_score(per_output, run, rule, tau, low, rates["nu"], rates["delta"], rates["pi"]),
                        "with_phi": model_score(per_output, run, rule, tau, with_phi, rates["nu"], rates["delta"],
                                                rates["pi"])}
                    for rule, tau in rule_names(run) if rule not in ("nvarc", "oracle")}
            entry["policies"][policy] = policy_entry
        pass1 = entry["policies"]["pass1"]
        solved = {s: sum(1 for t in design["design"][s]
                         if all(pass1_answer(records, t, i, budget) for i in range(per_output["tasks"][t]["m"])))
                  for s in STRATA}
        entry["solved_by_stratum"] = solved
        entry["qwen_only_reproduced"] = solved["qwen_only"]
        costs = [tokens_at(r, budget) for (t, i, a), r in records.items() if a == 0 and attempted(r)
                 and f"{t}_{i}" in outputs and tokens_at(r, budget) is not None]
        retry_costs = [tokens_at(r, budget) for (t, i, a), r in records.items() if a == 1 and attempted(r)
                       and tokens_at(r, budget) is not None]
        mean_tokens = statistics.mean(costs) if costs else None
        entry["mean_decode_tokens_per_output"] = mean_tokens
        entry["retry_tokens_per_output"] = (sum(retry_costs) / len(costs)) if costs else None
        entry["fits"] = {}
        for rule, tau in [("qa", None)] + [(r, tau) for r in ("qg", "ag") for tau in TAUS]:
            fraction = qwen_fraction(per_output, rule, tau)
            fit = fitting_option(mean_tokens, tok_s, fraction) if mean_tokens and tok_s else None
            name = label(rule, tau)
            entry["fits"][name] = {"qwen_task_share": fraction, "nvarc_option": fit[2] if fit else None,
                                   "qwen_hours": qwen_hours(mean_tokens, tok_s, fraction) if mean_tokens and tok_s
                                   else None}
            if not fit:
                continue
            runs = GATED_RUNS if rule in ("qg", "ag") else RUNS
            point = [pass1["model"][run][name]["point"] - nvarc_120[run] + fit[1] for run in runs]
            low = [pass1["model"][run][name]["low"] - nvarc_120[run] + fit[1] for run in runs]
            direct = [pass1["exact"][run][name]["task_wins"] >= pass1["exact"][run][name]["task_losses"] for run in runs]
            candidates.append({"budget": budget, "rule": name, "nvarc_option": fit[2], "net_point": point,
                               "net_low": low, "direct_ok": all(direct), "reproduced": solved["qwen_only"]})
        report["budgets"][budget] = entry
    report["candidates"] = candidates
    report["coverage"] = coverage(records, design, per_output)
    report.update(decide(report, per_output, records, outputs, tok_s))
    return report


def pass1_answer(records, task, index, budget):
    record = records.get((task, index, 0))
    return bool(record and attempted(record) and answer_at(record, budget)[0])


def coverage(records, design, per_output):
    """Outputs with a finished first attempt, per stratum (Wave 1 alone covers only qwen_only)."""
    return {s: sum(1 for t in design["design"][s] for i in range(per_output["tasks"][t]["m"])
                   if records.get((t, i, 0)) and attempted(records[(t, i, 0)])) for s in STRATA}


def decide(report, per_output, records, outputs, tok_s):
    """Pre-registered (a)-(c) plus the amended (d) net gain and (e) direct check; see notes/e2b_qwen_budget_curve.md.
    PARTIAL when a stratum has no measured output: the 120-task model would silently use a rate of 0 for it."""
    if not all(report["coverage"].values()):
        return {"verdict": "PARTIAL", "selected": None, "near_misses": [], "qwen_primary": [],
                "infra_ok": report["infra_failures"] <= 2}
    infra_ok = report["infra_failures"] <= 2
    passing = [c for c in report["candidates"] if c["reproduced"] >= 5 and infra_ok and c["direct_ok"]
               and min(c["net_point"]) >= NET_GAIN_PTS and statistics.mean(c["net_low"]) >= 0]
    near = [c for c in report["candidates"] if c["reproduced"] >= 5 and infra_ok
            and min(c["net_point"]) >= NET_GAIN_PTS and statistics.mean(c["net_low"]) < 0]
    primary = []
    for budget, entry in report["budgets"].items():
        rates = entry["policies"]["pass1"]["rates"]
        mean_tokens = entry["mean_decode_tokens_per_output"]
        if not (mean_tokens and tok_s and qwen_hours(mean_tokens, tok_s, 1.0) <= TIME_LIMIT_HOURS):
            continue
        alone = []
        for run in RUNS:
            rho = {s: rates[run]["rho"][s][0] for s in QWEN_STRATA}
            score = 100 * statistics.mean(rho.get(info["stratum"], 0.0) for info in per_output["tasks"].values())
            alone.append(score - report["nvarc_120"][run])
        if min(alone) >= 3.0:
            primary.append({"budget": budget, "net_vs_nvarc": alone})
    best = max(passing, key=lambda c: statistics.mean(c["net_point"])) if passing else None
    verdict = ("GO-hybrid" if best else "GO-Qwen-primary" if primary else "INCONCLUSIVE" if near else "NO-GO")
    return {"verdict": verdict, "selected": best, "near_misses": near, "qwen_primary": primary,
            "infra_ok": infra_ok}


def print_plan(per_output):
    print(f"A10 time fit before any E2b data: hidden run {HIDDEN_OUTPUTS} outputs, limit {TIME_LIMIT_HOURS} h, "
          f"NVARC full {NVARC_FULL_HOURS} h, Qwen setup {QWEN_SETUP_HOURS} h; every trace assumed to reach the budget")
    print("gate share of eval tasks:", {tau: round(gate_fraction(per_output, tau), 3) for tau in TAUS},
          "(hidden set probably higher: NVARC is contaminated on eval)")
    for row in plan_table(per_output):
        print(f"  {row['scenario']:34s} {row['rule']:8s} share {row['qwen_task_share']:.2f} | {row['nvarc'][:28]:28s} "
              f"| rollouts {row['rollouts']} | max thinking tokens/output {row['max_thinking_tokens']:>7,}")


def print_report(report):
    print("NVARC exact on 120 tasks:", {run: round(v, 2) for run, v in report["nvarc_120"].items()})
    print(f"throughput {report['tok_s']} tok/s | infra failures {report['infra_failures']} | missing outputs "
          f"{len(report['missing_outputs'])} | measured outputs per stratum {report['coverage']} | "
          f"gate share {report['gate_fraction_eval']}")
    for budget, entry in report["budgets"].items():
        pass1 = entry["policies"]["pass1"]
        print(f"\n== thinking budget {budget}: Qwen-only reproduced {entry['qwen_only_reproduced']}/12, solved "
              f"{entry['solved_by_stratum']}, decode tokens/output {entry['mean_decode_tokens_per_output']}")
        for run in RUNS:
            rates = pass1["rates"][run]
            print(f"   {run}: rho qwen_only {rates['rho']['qwen_only'][0]:.2f} (80% {rates['rho']['qwen_only'][1]:.2f}-"
                  f"{rates['rho']['qwen_only'][2]:.2f}), both {rates['rho']['both'][0]:.2f}, no grid {rates['nu']:.2f}, "
                  f"dup {rates['delta']:.2f}, pool match {rates['pi']:.2f}")
            exact = pass1["exact"][run]
            print("      32 tasks exact (unweighted/weighted, wins-losses): " + " | ".join(
                f"{k} {v['unweighted']:.1f}/{v['weighted']:.1f} {v['task_wins']}-{v['task_losses']}"
                for k, v in exact.items()))
            print("      120-task model (point/low): " + " | ".join(
                f"{k} {v['point']:.1f}/{v['low']:.1f}" for k, v in pass1["model"][run].items()))
        print("   fits:", {k: v["nvarc_option"] for k, v in entry["fits"].items()})
    print(f"\nVERDICT: {report['verdict']} | selected {report['selected']} | Qwen-primary {report['qwen_primary']}")
    print(f"Caveats: the best of {len(report['candidates'])} (rule, budget) candidates is selected; the 120-task model "
          "counts no Qwen solves outside the strata ARC Prize's Qwen solved; tau values were chosen after seeing "
          "NVARC's eval outcomes (no Qwen data).")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="*")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--design", default="analysis/2026-10-18/e2b_design.json")
    parser.add_argument("--per-output", default="analysis/2026-10-18/nvarc_eval_per_output.json")
    args = parser.parse_args()
    per_output = json.load(open(args.per_output))
    if args.plan or not args.results:
        print_plan(per_output)
        return
    report = analyze(args.results, json.load(open(args.design)), per_output)
    print_report(report)


if __name__ == "__main__":
    main()
