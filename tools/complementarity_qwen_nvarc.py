"""Measure overlap between Qwen3.8-27B (ARC Prize per-task results) and NVARC (our log) on the 120 public eval tasks.

Usage: python tools/complementarity_qwen_nvarc.py <arcprize_results_text.txt> <nvarc_log.txt> <evaluation_challenges.json>

<arcprize_results_text.txt> is the text of https://arcprize.org/results/alibaba-qwen3-8-27b
(the "ARC-AGI-2 Public Eval" table: task id, then pass/fail marks for XHigh, Medium, Low, None).
NVARC per-output correctness comes from the decoder's solved set (score_kgmon) in the log.

Caveat: both systems may be contaminated on the public eval set, so overlaps here are
indicative only; the hidden test set is the real target.
"""
import ast
import json
import re
import sys

LEVELS = ["XHigh", "Medium", "Low", "None"]


def parse_arcprize_table(lines):
    """Return {task_id: {level: bool}} from the public-eval table section."""
    results = {}
    start = None
    for index, line in enumerate(lines):
        if line.strip() == "ARC-AGI-2 Public Eval":
            start = index
            break
    if start is None:
        raise SystemExit("table header 'ARC-AGI-2 Public Eval' not found")
    index = start
    while index < len(lines):
        token = lines[index].strip()
        if re.fullmatch(r"[0-9a-f]{8}", token):
            marks = []
            look = index + 1
            while look < len(lines) and len(marks) < 4:
                mark = lines[look].strip()
                if mark in ("✓", "✗"):
                    marks.append(mark == "✓")
                elif mark:
                    break
                look += 1
            if len(marks) == 4:
                results[token] = dict(zip(LEVELS, marks))
            index = look
            continue
        if results and token.startswith("ARC-AGI") and token != "ARC-AGI-2 Public Eval":
            break
        index += 1
    return results


def nvarc_solved_outputs(log_text):
    sets = [ast.literal_eval(line.strip()) for line in log_text.splitlines()
            if line.strip().startswith("{") and line.strip().endswith("}")]
    names = re.findall(r"acc:\s*[\d.]+/\s*\d+ \('?(\w+)'?\)", log_text)
    by_name = dict(zip(names, sets))
    return by_name["score_kgmon"]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with open(sys.argv[1], encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    qwen = parse_arcprize_table(lines)
    log_text = open(sys.argv[2], encoding="utf-8", errors="replace").read()
    nvarc_outputs = nvarc_solved_outputs(log_text)
    challenges = json.load(open(sys.argv[3]))

    print(f"ARC Prize table rows parsed: {len(qwen)} tasks (eval set has {len(challenges)})")
    missing = sorted(set(challenges) - set(qwen))
    if missing:
        print(f"  tasks missing from table: {missing[:10]}")

    nvarc_full_tasks = set()
    for task_id, task in challenges.items():
        outputs = [f"{task_id}_{i}" for i in range(len(task["test"]))]
        if all(key in nvarc_outputs for key in outputs):
            nvarc_full_tasks.add(task_id)

    print(f"\nNVARC (kgmon, rokaiya run): fully solved tasks {len(nvarc_full_tasks)}/120")
    for level in LEVELS:
        qwen_tasks = {task for task, marks in qwen.items() if marks[level]}
        both = qwen_tasks & nvarc_full_tasks
        only_qwen = qwen_tasks - nvarc_full_tasks
        only_nvarc = nvarc_full_tasks - qwen_tasks
        union = qwen_tasks | nvarc_full_tasks
        print(f"  Qwen3.8-27B {level:6s}: solves {len(qwen_tasks):3d}/120 | both {len(both):3d} | "
              f"only Qwen {len(only_qwen):3d} | only NVARC {len(only_nvarc):3d} | union {len(union):3d}/120 "
              f"({100 * len(union) / 120:.1f}%)")
    xhigh_only = sorted({t for t, m in qwen.items() if m["XHigh"]} - nvarc_full_tasks)
    low_only = sorted({t for t, m in qwen.items() if m["Low"]} - nvarc_full_tasks)
    print(f"\n  tasks solved by Qwen XHigh but not NVARC: {xhigh_only}")
    print(f"  tasks solved by Qwen Low   but not NVARC: {low_only}")


if __name__ == "__main__":
    main()
