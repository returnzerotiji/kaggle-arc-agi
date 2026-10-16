"""Symbolic plausibility checks for a candidate test output, derived only from a task's train pairs.

Used two ways:
  * as a library (shape_constraint, color_constraint, violations) for candidate filtering;
  * as a script: measure how often the TRUE answers would be rejected (false-rejection rate).

Usage: python tools/constraint_filters.py <data_dir>
"""
import json
import os
import sys
from fractions import Fraction


def shape_of(grid):
    return (len(grid), len(grid[0]))


def colors_of(grid):
    found = set()
    for row in grid:
        for value in row:
            found.add(value)
    return found


def shape_constraint(train_pairs, test_input):
    """Return the single output shape implied by the train pairs, or None if no simple rule fits."""
    input_shapes = [shape_of(pair["input"]) for pair in train_pairs]
    output_shapes = [shape_of(pair["output"]) for pair in train_pairs]
    if all(i == o for i, o in zip(input_shapes, output_shapes)):
        return shape_of(test_input)
    if len(set(output_shapes)) == 1:
        return output_shapes[0]
    height_ratios = {Fraction(o[0], i[0]) for i, o in zip(input_shapes, output_shapes)}
    width_ratios = {Fraction(o[1], i[1]) for i, o in zip(input_shapes, output_shapes)}
    if len(height_ratios) == 1 and len(width_ratios) == 1:
        height_ratio = height_ratios.pop()
        width_ratio = width_ratios.pop()
        test_height, test_width = shape_of(test_input)
        height = test_height * height_ratio
        width = test_width * width_ratio
        if height.denominator == 1 and width.denominator == 1:
            return (int(height), int(width))
    return None


def color_constraint(train_pairs, test_input):
    """Colors a plausible output may use: colors of the test input plus colors seen in any train output."""
    allowed = set(colors_of(test_input))
    for pair in train_pairs:
        allowed |= colors_of(pair["output"])
    return allowed


def violations(train_pairs, test_input, candidate):
    """List the rule names a candidate grid violates."""
    broken = []
    expected_shape = shape_constraint(train_pairs, test_input)
    if expected_shape is not None and shape_of(candidate) != expected_shape:
        broken.append("shape")
    if not colors_of(candidate) <= color_constraint(train_pairs, test_input):
        broken.append("color")
    return broken


def false_rejection_report(challenges, solutions, label):
    total = 0
    shape_rule_applies = 0
    shape_rejects = []
    color_rejects = []
    for task_id, task in challenges.items():
        for index, test_item in enumerate(task["test"]):
            answer = solutions[task_id][index]
            total += 1
            if shape_constraint(task["train"], test_item["input"]) is not None:
                shape_rule_applies += 1
            broken = violations(task["train"], test_item["input"], answer)
            if "shape" in broken:
                shape_rejects.append(f"{task_id}_{index}")
            if "color" in broken:
                color_rejects.append(f"{task_id}_{index}")
    print(f"{label}: {total} true answers; shape rule applies to {shape_rule_applies}")
    print(f"   shape rule rejects TRUE answer: {len(shape_rejects)} ({100 * len(shape_rejects) / total:.2f}%) {shape_rejects[:8]}")
    print(f"   color rule rejects TRUE answer: {len(color_rejects)} ({100 * len(color_rejects) / total:.2f}%) {color_rejects[:8]}")


def main():
    data_dir = sys.argv[1]
    for split in ("training", "evaluation"):
        with open(os.path.join(data_dir, f"arc-agi_{split}_challenges.json")) as handle:
            challenges = json.load(handle)
        with open(os.path.join(data_dir, f"arc-agi_{split}_solutions.json")) as handle:
            solutions = json.load(handle)
        false_rejection_report(challenges, solutions, split)


if __name__ == "__main__":
    main()
