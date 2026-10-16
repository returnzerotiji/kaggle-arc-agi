"""Explain, from an NVARC log alone, why correct generated answers miss the top-2.

Usage: python tools/ranking_failure_analysis.py <log.txt> <evaluation_challenges.json>

What the log contains (and therefore what we can measure without candidate files):
  * "scoring <view> #n"        -> printed once per NEW distinct candidate grid of an output
  * "decoding [v1, v2, v3, v4]" -> the augmented views decoded, in batches of 4
  * "ALL_CORRECT: beam - aug_mean shape [view.outI]" -> every occurrence of the CORRECT grid
  * "timeout after" lines and the solved-key sets per selection algorithm
What it does NOT contain: scores of the wrong candidates, so exact rank positions
need the candidate files (harvest run).

Selection formulas in the notebook (all occurrences of one grid share the same score_aug):
  kgmon     = occurrences - mean(score_aug)
  probmul_3 = sum over occurrences of (3 - beam_score) + sum over the 8 augmentations of (3 - s)
"""
import ast
import json
import re
import statistics
import sys


def base_key(view_key):
    return view_key.split(".")[0]


def parse_log(text):
    distinct_candidates = {}
    views_decoded = {}
    correct_occurrences = {}
    timed_out_tasks = set()
    for line in text.splitlines():
        match = re.search(r"\] scoring (\S+) #\d+", line)
        if match:
            key = base_key(match.group(1))
            distinct_candidates[key] = distinct_candidates.get(key, 0) + 1
            continue
        match = re.search(r"\] decoding \[(.*)\]", line)
        if match:
            for view in re.findall(r"'([^']+)'", match.group(1)):
                key = base_key(view)
                views_decoded[key] = views_decoded.get(key, 0) + 1
            continue
        match = re.search(r"ALL_CORRECT:\s*([\d.]+)\s*-\s*([\d.]+)\s+\S+\s+\[(\S+)\]", line)
        if match:
            key = base_key(match.group(3))
            entry = correct_occurrences.setdefault(key, {"beams": [], "aug_mean": float(match.group(2))})
            entry["beams"].append(float(match.group(1)))
            continue
        match = re.search(r"timeout after [\d.]+s for puzzle (\w+)", line)
        if match:
            timed_out_tasks.add(match.group(1))
    return distinct_candidates, views_decoded, correct_occurrences, timed_out_tasks


def solved_sets(text):
    result = {}
    pending = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("{") and line.endswith("}"):
            pending = ast.literal_eval(line)
            continue
        match = re.search(r"acc:\s*[\d.]+/\s*\d+ \('?(\w+)'?\)", line)
        if match and pending is not None:
            result.setdefault(match.group(1), pending)
            pending = None
    return result


def describe(values):
    if not values:
        return "n/a"
    return f"median {statistics.median(values):6.2f}  (min {min(values):6.2f}, max {max(values):6.2f})"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
    distinct, views, correct, timed_out = parse_log(text)
    sets = solved_sets(text)
    kgmon_hits = sets["score_kgmon"]
    probmul_hits = sets["score_full_probmul_3"]

    rows = []
    for key, entry in sorted(correct.items()):
        occurrences = len(entry["beams"])
        aug_mean = entry["aug_mean"]
        rows.append({
            "key": key,
            "occurrences": occurrences,
            "views": views.get(key, 0),
            "distinct": distinct.get(key, 0),
            "best_beam": min(entry["beams"]),
            "aug_mean": aug_mean,
            "kgmon": occurrences - aug_mean,
            "probmul": sum(3 - b for b in entry["beams"]) + 8 * (3 - aug_mean),
            "kgmon_hit": key in kgmon_hits,
            "probmul_hit": key in probmul_hits,
            "timeout": key.split("_")[0] in timed_out,
        })

    print(f"outputs with the correct grid generated: {len(rows)}")
    print(f"selected by kgmon: {sum(r['kgmon_hit'] for r in rows)}   by probmul_3: {sum(r['probmul_hit'] for r in rows)}\n")
    header = f"{'output':12s} {'occ/views':>9s} {'distinct':>8s} {'bestbeam':>8s} {'aug_mean':>8s} {'kgmon':>7s} {'probmul':>8s}  kgmon probmul timeout"
    print("MISSED by kgmon (correct grid generated but not in top-2):")
    print(header)
    for r in rows:
        if not r["kgmon_hit"]:
            print(f"{r['key']:12s} {r['occurrences']:>4d}/{r['views']:<4d} {r['distinct']:>8d} {r['best_beam']:8.3f} {r['aug_mean']:8.3f} "
                  f"{r['kgmon']:7.2f} {r['probmul']:8.2f}  {'hit' if r['kgmon_hit'] else 'MISS':5s} {'hit' if r['probmul_hit'] else 'MISS':7s} {'yes' if r['timeout'] else ''}")

    hits = [r for r in rows if r["kgmon_hit"]]
    misses = [r for r in rows if not r["kgmon_hit"]]
    print("\nFeature distributions of the CORRECT candidate (hits vs misses under kgmon):")
    for feature in ("occurrences", "distinct", "best_beam", "aug_mean"):
        print(f"  {feature:12s} hits:   {describe([r[feature] for r in hits])}")
        print(f"  {'':12s} misses: {describe([r[feature] for r in misses])}")
    shares = [r["occurrences"] / r["views"] for r in rows if r["views"]]
    print(f"\n  occurrence share (occ/views) hits {describe([r['occurrences'] / r['views'] for r in hits if r['views']])}")
    print(f"  occurrence share (occ/views) miss {describe([r['occurrences'] / r['views'] for r in misses if r['views']])}")


if __name__ == "__main__":
    main()
