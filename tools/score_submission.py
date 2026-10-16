"""Validate and score an ARC Prize submission.json with the official metric.

Usage: python tools/score_submission.py <submission.json> <challenges.json> <solutions.json> [--list]

Official metric (Kaggle overview): a test output scores 1 if attempt_1 or attempt_2 equals the
ground-truth grid exactly (same shape, every cell), else 0; the final score is the number of
solved test outputs divided by the total number of test outputs.
"""
import json
import sys


def validate_grid(grid):
    if not isinstance(grid, list) or not grid:
        return "not a non-empty list"
    width = len(grid[0]) if isinstance(grid[0], list) else -1
    if width < 1 or width > 30 or len(grid) > 30:
        return "bad dimensions"
    for row in grid:
        if not isinstance(row, list) or len(row) != width:
            return "ragged rows"
        for value in row:
            if not isinstance(value, int) or isinstance(value, bool) or value < 0 or value > 9:
                return f"bad cell value {value!r}"
    return None


def validate_submission(submission, challenges):
    problems = []
    for task_id, task in challenges.items():
        entries = submission.get(task_id)
        if not isinstance(entries, list):
            problems.append(f"{task_id}: missing")
            continue
        if len(entries) != len(task["test"]):
            problems.append(f"{task_id}: {len(entries)} entries for {len(task['test'])} test inputs")
        for index, entry in enumerate(entries):
            for attempt in ("attempt_1", "attempt_2"):
                if attempt not in entry:
                    problems.append(f"{task_id}[{index}]: no {attempt}")
                    continue
                problem = validate_grid(entry[attempt])
                if problem:
                    problems.append(f"{task_id}[{index}].{attempt}: {problem}")
    for task_id in submission:
        if task_id not in challenges:
            problems.append(f"{task_id}: not in challenges")
    return problems


def score_submission(submission, solutions):
    solved = []
    attempt_2_only = []
    total = 0
    for task_id, answers in solutions.items():
        entries = submission.get(task_id, [])
        for index, answer in enumerate(answers):
            total += 1
            if index >= len(entries):
                continue
            first_correct = entries[index].get("attempt_1") == answer
            second_correct = entries[index].get("attempt_2") == answer
            if first_correct or second_correct:
                solved.append(f"{task_id}_{index}")
            if second_correct and not first_correct:
                attempt_2_only.append(f"{task_id}_{index}")
    return solved, attempt_2_only, total


def main():
    submission = json.load(open(sys.argv[1]))
    challenges = json.load(open(sys.argv[2]))
    solutions = json.load(open(sys.argv[3]))
    problems = validate_submission(submission, challenges)
    print(f"format problems: {len(problems)}")
    for problem in problems[:20]:
        print("  ", problem)
    solved, attempt_2_only, total = score_submission(submission, solutions)
    print(f"solved test outputs: {len(solved)}/{total} = {100 * len(solved) / total:.2f}%  "
          f"(of which only attempt_2 correct: {len(attempt_2_only)})")
    if "--list" in sys.argv:
        print("solved:", sorted(solved))


if __name__ == "__main__":
    main()
