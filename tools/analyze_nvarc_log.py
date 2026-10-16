"""Analyze an NVARC notebook log (outputs.txt) from a full 120-task evaluation run.

Usage: python -I analyze_nvarc_log.py <outputs.txt> <arc-prize-zip>

Reports per-task timing, a simulation of the 240-task hidden rerun budget,
and the official per-test-output metric for each selection algorithm.
"""
import ast
import json
import re
import statistics
import sys
import zipfile


def parse_timings(text):
    finished = {}
    for match in re.finditer(r"\[Rank (\d)\] finished (\w+) in ([\d.]+)s", text):
        finished[match.group(2)] = (int(match.group(1)), float(match.group(3)))
    training = {}
    for match in re.finditer(r"training stats for puzzle (\w+): .*?'train_runtime': ([\d.]+)", text):
        training[match.group(1)] = float(match.group(2))
    return finished, training


def parse_correct_sets(text):
    """The decoder prints one python set of solved '<task>_<testindex>' keys per algorithm."""
    sets = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            sets.append(ast.literal_eval(line))
        elif line == "set()":
            sets.append(set())
    names = re.findall(r"acc:\s*[\d.]+/\s*\d+ \('(\w+)'\)", text)
    return list(zip(names, sets))


def simulate_queue(task_times_in_order, gpu_count, budget_seconds):
    """Greedy queue: each free GPU takes the next task. Returns how many tasks start before the budget."""
    gpu_free_at = [0.0] * gpu_count
    completed = 0
    for duration in task_times_in_order:
        gpu = gpu_free_at.index(min(gpu_free_at))
        if gpu_free_at[gpu] > budget_seconds:
            break
        gpu_free_at[gpu] += duration
        completed += 1
    return completed


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with open(sys.argv[1], encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    with zipfile.ZipFile(sys.argv[2]) as zip_file:
        challenges = json.load(zip_file.open("arc-agi_evaluation_challenges.json"))

    finished, training = parse_timings(text)
    totals = sorted(seconds for _, seconds in finished.values())
    print(f"tasks finished: {len(finished)} / {len(challenges)}")
    print(f"total time per task: mean {statistics.mean(totals):.0f}s, median {statistics.median(totals):.0f}s, "
          f"p90 {totals[int(0.9 * len(totals))]:.0f}s, max {totals[-1]:.0f}s")
    train_times = sorted(training.values())
    print(f"training time per task: mean {statistics.mean(train_times):.0f}s, max {train_times[-1]:.0f}s")
    gpu_seconds = sum(totals)
    print(f"sum over 120 tasks: {gpu_seconds / 3600:.1f} GPU-hours "
          f"(= {gpu_seconds / 4 / 3600:.1f} wall-hours on 4 GPUs)")

    budget = 12 * 3600 - 600 - 900   # notebook stops at 12h-10min; ~15 min for model loading/startup
    ordered_keys = sorted(challenges)
    times_in_queue_order = [finished.get(key, (0, 1200.0))[1] for key in ordered_keys]
    hidden_like = times_in_queue_order + times_in_queue_order   # 240 tasks with the same time profile
    started = simulate_queue(hidden_like, gpu_count=4, budget_seconds=budget)
    print(f"SIMULATED 240-task hidden rerun: {started}/240 tasks would start before the time budget "
          f"({240 - started} tasks starved)")

    total_outputs = sum(len(task["test"]) for task in challenges.values())
    print(f"\nofficial metric = solved test outputs / {total_outputs} outputs; per-task metric = mean over 120 tasks")
    for name, solved_keys in parse_correct_sets(text):
        per_output = len(solved_keys) / total_outputs
        per_task = 0.0
        for key in solved_keys:
            task_id = key.split("_")[0]
            per_task += 1 / len(challenges[task_id]["test"])
        print(f"  {name:22s}: {len(solved_keys):3d}/{total_outputs} outputs = {100 * per_output:5.2f}% official | "
              f"per-task {per_task:5.1f}/120 = {100 * per_task / 120:5.2f}%")


if __name__ == "__main__":
    main()
