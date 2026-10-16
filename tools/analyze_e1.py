"""Analyse E1 (Qwen3.8-27B on 4xL4) and project its value next to NVARC.

Usage: python tools/analyze_e1.py <e1_results.json>

Projection assumptions (fixed before E1 ran; see EXPERIMENTS.md):
  * hidden set: 240 tasks; NVARC unchanged hidden runtime median 10.82 h (588 real submissions)
  * NVARC capped at 700 s/task -> worker time x0.795 (simulate_nvarc_cuts.py); est. loss 3/45 eval outputs
  * notebook limit 12 h, keep a 25 min safety margin
  * Qwen solve rate on NVARC-unsolved tasks: ARC Prize eval pass@2 (low 11/90, xhigh 28/90),
    scaled by E1's reproduction ratio (our pass@1 vs ARC Prize on the pre-registered tasks)
  * ensemble may displace NVARC attempt_2: up to 5/172 eval outputs (measured), assume half when gated
"""
import json
import statistics
import sys

HIDDEN_TASKS = 240
NVARC_HIDDEN_HOURS = 10.82
NVARC_OVERHEAD_HOURS = 0.4
CAP_TIME_FRACTION = 0.795
SAFETY_HOURS = 25 / 60
NVARC_CAP_LOSS_POINTS = 100 * 3 / 172
ATTEMPT2_DISPLACEMENT_POINTS = 100 * 2.5 / 172
ARC_PRIZE_RATE = {"low": 11 / 90, "xhigh": 28 / 90}
ARC_PRIZE_EXPECTED = {"low": 8, "xhigh": 4}     # pre-registered tasks ARC Prize solved at that effort


def steady_throughput(metrics):
    """Tokens/s between the first and last sample with >= 8 running requests."""
    busy = [m for m in metrics if "generated" in m and m.get("running", 0) >= 8]
    if len(busy) < 2:
        return None
    return (busy[-1]["generated"] - busy[0]["generated"]) / (busy[-1]["t"] - busy[0]["t"])


def overall_throughput(metrics):
    points = [m for m in metrics if "generated" in m]
    if len(points) < 2:
        return None
    return (points[-1]["generated"] - points[0]["generated"]) / (points[-1]["t"] - points[0]["t"])


def main():
    results = json.load(open(sys.argv[1]))
    print("errors:", results.get("errors"))
    print("env versions:", results.get("env_versions"))
    print("weights verification:", results.get("weights_verification"))
    print("extra wheels:", results.get("extra_wheels"))
    print("server options used:", results.get("server_options"))
    setup_minutes = (results.get("generation_started", 0)) / 60
    print(f"install {results.get('install_seconds', 0) / 60:.1f} min | server start "
          f"{results.get('server_start_seconds', 0) / 60:.1f} min | total setup {setup_minutes:.1f} min")

    steady = steady_throughput(results["metrics"])
    overall = overall_throughput(results["metrics"])
    print(f"throughput: steady (>=8 running) {steady} tok/s | overall {overall} tok/s")
    memory = [m.get("gpu_memory_mib") for m in results["metrics"] if m.get("gpu_memory_mib")]
    if memory:
        print("GPU memory (used,total MiB per GPU) during generation:", memory[len(memory) // 2])
    for line in results.get("server_capacity_log", [])[-6:]:
        print("   server:", line)

    tokens = {"low": [], "xhigh": []}
    truncated = {"low": 0, "xhigh": 0}
    solved_tasks = {"low": set(), "xhigh": set()}
    requests = {"low": 0, "xhigh": 0}
    for record in results["requests"]:
        effort = record["effort"]
        requests[effort] += 1
        if "completion_tokens" in record:
            tokens[effort].append(record["completion_tokens"])
            if record.get("finish_reason") == "length":
                truncated[effort] += 1
            if record.get("correct"):
                solved_tasks[effort].add(record["task"])
    for effort in ("low", "xhigh"):
        finished = tokens[effort]
        median = statistics.median(finished) if finished else None
        print(f"[{effort}] requests {requests[effort]}, finished {len(finished)}, truncated {truncated[effort]}, "
              f"median completion tokens {median}, tasks with a correct output {sorted(solved_tasks[effort])}")
    summary = results.get("summary", {})
    print("summary:", summary)

    rate = steady or overall
    if not rate:
        print("no throughput measured -> no projection")
        return
    nvarc_capped_hours = (NVARC_HIDDEN_HOURS - NVARC_OVERHEAD_HOURS) * CAP_TIME_FRACTION + NVARC_OVERHEAD_HOURS
    qwen_hours = 12 - SAFETY_HOURS - nvarc_capped_hours - setup_minutes / 60
    print(f"\nprojection: NVARC capped ~{nvarc_capped_hours:.1f} h -> Qwen generation budget ~{qwen_hours:.2f} h")
    for effort in ("low", "xhigh"):
        if not tokens[effort]:
            continue
        per_attempt = statistics.median(tokens[effort])
        attempts = min(HIDDEN_TASKS, qwen_hours * 3600 * rate / per_attempt)
        reproduction = len(solved_tasks[effort]) / ARC_PRIZE_EXPECTED[effort]
        solve_rate = ARC_PRIZE_RATE[effort] * min(1.0, reproduction)
        gain = 100 * attempts * solve_rate * 0.8 / HIDDEN_TASKS
        net = gain - NVARC_CAP_LOSS_POINTS - ATTEMPT2_DISPLACEMENT_POINTS
        print(f"  {effort:5s}: ~{attempts:.0f} attempts; reproduction {reproduction:.2f}; "
              f"gain ~{gain:.1f} pts - NVARC cap {NVARC_CAP_LOSS_POINTS:.1f} - attempt_2 "
              f"{ATTEMPT2_DISPLACEMENT_POINTS:.1f} = net ~{net:+.1f} pts (public-LB noise is ±2-4)")


if __name__ == "__main__":
    main()
