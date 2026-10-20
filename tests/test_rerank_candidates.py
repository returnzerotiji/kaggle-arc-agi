"""Safety and correctness tests for tools/rerank_candidates.py (third-party candidate dumps)."""
import bz2
import importlib.util
import os
import pickle
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import rerank_candidates as rc  # noqa: E402


class Exploit:
    """A pickle that would run a command when loaded with an unrestricted unpickler."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (os.system, (f"echo pwned > {self.marker}",))


def write_dump(path, payload):
    with bz2.BZ2File(path, "w") as handle:
        pickle.dump(payload, handle)


def test_restricted_unpickler_blocks_code_execution(tmp_path):
    marker = tmp_path / "executed.txt"
    dump = tmp_path / "abcd1234_0.view"
    write_dump(dump, [Exploit(marker)])
    with pytest.raises(pickle.UnpicklingError, match="blocked global"):
        rc.load_view_file(str(dump))
    assert not marker.exists()


def test_restricted_unpickler_loads_numpy_candidates(tmp_path):
    dump = tmp_path / "abcd1234_0.view"
    write_dump(dump, [{"beam_score": np.float32(0.25), "score_aug": [1.0, 2.0],
                       "solution": np.array([[1, 2], [3, 4]])}])
    loaded = rc.load_view_file(str(dump))
    assert rc.as_grid(loaded[0]["solution"]) == ((1, 2), (3, 4))


def test_selection_formulas_match_nvarc_decoder():
    path = os.path.join(ROOT, "reference", "rokaiya-output", "arc_decoder.py")
    spec = importlib.util.spec_from_file_location("nvarc_decoder", path)
    nvarc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nvarc)
    aug = [0.5, 1.5, 2.0, 0.25, 3.0, 1.0, 0.75, 2.5]
    beams = [0.1, 0.4, 0.9]
    guesses = [{"beam_score": b, "score_aug": aug, "solution": np.zeros((2, 2))} for b in beams]
    entry = {"beams": beams, "aug": aug}
    assert rc.kgmon(entry) == pytest.approx(nvarc.getter_kgmon(guesses))
    assert rc.probmul_3(entry) == pytest.approx(nvarc.getter_full_probmul_3(guesses))


def test_task_metric_averages_over_tasks():
    challenges = {"t1": {"test": [{}, {}]}, "t2": {"test": [{}]}}
    solved = {"t1_0": True, "t1_1": False, "t2_0": True}
    assert rc.task_metric(solved, challenges) == pytest.approx(75.0)
