import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from score_submission import score_submission, task_score, validate_submission  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "arc-prize-2026")


def load(name):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        pytest.skip(f"competition data not downloaded ({path}); see README, Reproducing step 2")
    with open(path) as handle:
        return json.load(handle)


def build_submission(solutions, make_attempts):
    submission = {}
    for task_id, answers in solutions.items():
        entries = []
        for answer in answers:
            first, second = make_attempts(answer)
            entries.append({"attempt_1": first, "attempt_2": second})
        submission[task_id] = entries
    return submission


def perfect_attempts(answer):
    return answer, [[0]]


def second_attempt_only(answer):
    return [[0]], answer


def wrong_attempts(answer):
    return [[0]], [[0]]


def test_perfect_submission_scores_every_output():
    challenges = load("arc-agi_evaluation_challenges.json")
    solutions = load("arc-agi_evaluation_solutions.json")
    submission = build_submission(solutions, perfect_attempts)
    assert validate_submission(submission, challenges) == []
    solved, attempt_2_only, total = score_submission(submission, solutions)
    assert total == 172
    assert len(solved) == 172
    assert attempt_2_only == []


def test_second_attempt_counts():
    solutions = load("arc-agi_evaluation_solutions.json")
    submission = build_submission(solutions, second_attempt_only)
    solved, attempt_2_only, total = score_submission(submission, solutions)
    assert len(solved) == total == len(attempt_2_only)


def test_wrong_grids_score_zero():
    solutions = load("arc-agi_evaluation_solutions.json")
    submission = build_submission(solutions, wrong_attempts)
    solved, _, _ = score_submission(submission, solutions)
    assert solved == []


def test_task_score_weights_tasks_not_outputs():
    solutions = {"a": [[[1]], [[2]]], "b": [[[3]]]}
    assert task_score(["a_0", "b_0"], solutions) == 75.0
    assert task_score(["a_0", "a_1"], solutions) == 50.0


def test_validator_catches_missing_attempt_and_bad_values():
    challenges = {"t1": {"train": [], "test": [{"input": [[0]]}, {"input": [[0]]}]}}
    submission = {"t1": [{"attempt_1": [[1, 2], [3]]}]}
    problems = validate_submission(submission, challenges)
    assert any("1 entries for 2 test inputs" in p for p in problems)
    assert any("no attempt_2" in p for p in problems)
    assert any("ragged rows" in p for p in problems)


def test_sample_submission_is_valid_for_the_test_file():
    challenges = load("arc-agi_test_challenges.json")
    submission = load("sample_submission.json")
    assert validate_submission(submission, challenges) == []
