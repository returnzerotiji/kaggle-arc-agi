"""Compare per-test-output correctness of two NVARC logs on the tasks both runs finished.

Usage: python tools/compare_runs.py <log_a.txt> <log_b.txt> <algorithm_name>

A log is the notebook output text. For each selection algorithm the NVARC decoder prints
the python set of solved '<task>_<test_index>' keys right before its 'acc:' line.
"""
import ast
import re
import sys


def finished_tasks(text):
    tasks = set()
    for match in re.finditer(r"\] finished (\w+) in", text):
        tasks.add(match.group(1))
    return tasks


def solved_sets_by_algorithm(text):
    result = {}
    pending_set = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if (line.startswith("{") and line.endswith("}")) or line == "set()":
            pending_set = ast.literal_eval(line) if line != "set()" else set()
            continue
        match = re.search(r"acc:\s*[\d.]+/\s*\d+ \('?(\w+)'?\)", line)
        if match and pending_set is not None:
            result.setdefault(match.group(1), pending_set)
            pending_set = None
    return result


def generated_correct(text):
    return set(re.findall(r"ALL_CORRECT:.*?\[(\w+_\d+)\.", text))


def keys_for_tasks(keys, tasks):
    selected = set()
    for key in keys:
        if key.split("_")[0] in tasks:
            selected.add(key)
    return selected


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    path_a, path_b, algorithm = sys.argv[1], sys.argv[2], sys.argv[3]
    text_a = open(path_a, encoding="utf-8", errors="replace").read()
    text_b = open(path_b, encoding="utf-8", errors="replace").read()
    shared_tasks = finished_tasks(text_a) & finished_tasks(text_b)
    print(f"tasks finished in both runs: {len(shared_tasks)}")

    solved_a = keys_for_tasks(solved_sets_by_algorithm(text_a)[algorithm], shared_tasks)
    solved_b = keys_for_tasks(solved_sets_by_algorithm(text_b)[algorithm], shared_tasks)
    generated_a = keys_for_tasks(generated_correct(text_a), shared_tasks)
    generated_b = keys_for_tasks(generated_correct(text_b), shared_tasks)

    print(f"[{algorithm}] solved outputs  A={len(solved_a)}  B={len(solved_b)}  both={len(solved_a & solved_b)}")
    print(f"  only A: {sorted(solved_a - solved_b)}")
    print(f"  only B: {sorted(solved_b - solved_a)}")
    print(f"correct grid generated     A={len(generated_a)}  B={len(generated_b)}  both={len(generated_a & generated_b)}")
    print(f"  generated only A: {sorted(generated_a - generated_b)}")
    print(f"  generated only B: {sorted(generated_b - generated_a)}")


if __name__ == "__main__":
    main()
