"""Write kernels/e2b-qwen-canary/e2b_qwen_canary.py: the E2b kernel with MODE defaulting to "canary" (Wave 1).

Kaggle runs one code file per kernel and cannot set environment variables, so Wave 1 is a copy of the Wave-2 file that
differs in one line. Run this after every change to the E2b kernel; tests/test_e2b_harness.py checks the two match.
"""
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MAIN = os.path.join(ROOT, "kernels", "e2b-qwen-budget-curve", "e2b_qwen_budget_curve.py")
CANARY = os.path.join(ROOT, "kernels", "e2b-qwen-canary", "e2b_qwen_canary.py")
FULL_LINE = 'MODE = ENV("E2B_MODE", "full")'
CANARY_LINE = 'MODE = ENV("E2B_MODE", "canary")'


def canary_source(text):
    assert text.count(FULL_LINE) == 1, "the E2b kernel must define MODE exactly once"
    return text.replace(FULL_LINE, CANARY_LINE)


if __name__ == "__main__":
    with open(MAIN, encoding="utf-8") as handle:
        source = canary_source(handle.read())
    with open(CANARY, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(source)
    print(f"wrote {CANARY}")
