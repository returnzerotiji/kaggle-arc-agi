"""Estimate what NVARC loses when its compute is cut, using only an existing full-eval log.

Usage: python tools/simulate_nvarc_cuts.py <nvarc_log.txt>

Per task the log gives: training time, the ordered "decoding [4 views]" batches, the total
time, and every view where the CORRECT grid appeared (ALL_CORRECT lines).
Assumption: inference time is split evenly across a task's batches (rough).

For each cut we report, over the outputs the baseline solved (kgmon):
  still_generated = correct grid still appears in at least one kept view (upper bound on keeping it)
  share_kept      = correct grid keeps >= its original fraction of views (a rough proxy that the
                    kgmon count advantage survives; NOT a guarantee — wrong candidates are unseen)
and the total GPU time of the cut pipeline.
"""
import ast
import re
import sys


def parse(text):
    tasks = {}
    current_rank_task = {}
    for line in text.splitlines():
        match = re.search(r"\[Rank (\d)\] training stats for puzzle (\w+):.*?'train_runtime': ([\d.]+)", line)
        if match:
            rank, task, seconds = match.group(1), match.group(2), float(match.group(3))
            tasks.setdefault(task, {"batches": [], "train": seconds, "total": None})
            tasks[task]["train"] = seconds
            current_rank_task[rank] = task
            continue
        match = re.search(r"\[Rank (\d)\] decoding \[(.*)\]", line)
        if match:
            views = re.findall(r"'([^']+)'", match.group(2))
            task = views[0].split(".")[0].split("_")[0]
            tasks.setdefault(task, {"batches": [], "train": 0.0, "total": None})
            tasks[task]["batches"].append(views)
            continue
        match = re.search(r"finished (\w+) in ([\d.]+)s", line)
        if match:
            tasks.setdefault(match.group(1), {"batches": [], "train": 0.0, "total": None})
            tasks[match.group(1)]["total"] = float(match.group(2))
    correct_views = {}
    for match in re.finditer(r"ALL_CORRECT:.*?\[(\S+?)\.out\d+\]", text):
        view = match.group(1)
        output_key = view.split(".")[0]
        correct_views.setdefault(output_key, set()).add(view)
    sets = [ast.literal_eval(line.strip()) for line in text.splitlines()
            if line.strip().startswith("{") and line.strip().endswith("}")]
    names = re.findall(r"acc:\s*[\d.]+/\s*\d+ \('?(\w+)'?\)", text)
    solved = dict(zip(names, sets))["score_kgmon"]
    return tasks, correct_views, solved


def views_of_output(task_info, output_key):
    found = []
    for batch in task_info["batches"]:
        for view in batch:
            if view.split(".")[0] == output_key:
                found.append(view)
    return found


def evaluate_cut(tasks, correct_views, solved, keep_batch):
    """keep_batch(task_info, batch_index) -> bool. Returns (still_generated, share_kept, gpu_seconds)."""
    still_generated = 0
    share_kept = 0
    gpu_seconds = 0.0
    for task, info in tasks.items():
        batch_count = max(1, len(info["batches"]))
        per_batch = max(0.0, (info["total"] or 0.0) - info["train"]) / batch_count
        kept_indices = [i for i in range(len(info["batches"])) if keep_batch(info, i)]
        gpu_seconds += info["train"] + per_batch * len(kept_indices)
        kept_views = set()
        for i in kept_indices:
            kept_views.update(info["batches"][i])
        for output_key in [k for k in solved if k.split("_")[0] == task]:
            all_views = views_of_output(info, output_key)
            correct_all = correct_views.get(output_key, set())
            correct_kept = correct_all & kept_views
            views_kept = [v for v in all_views if v in kept_views]
            if correct_kept:
                still_generated += 1
                if views_kept and len(correct_kept) / len(views_kept) >= len(correct_all) / max(1, len(all_views)):
                    share_kept += 1
    return still_generated, share_kept, gpu_seconds


def keep_all(info, index):
    return True


def keep_first_half(info, index):
    return index < (len(info["batches"]) + 1) // 2


def make_time_cap(cap_seconds):
    def keep_under_cap(info, index):
        per_batch = max(0.0, (info["total"] or 0.0) - info["train"]) / max(1, len(info["batches"]))
        return info["train"] + per_batch * (index + 1) <= cap_seconds or index == 0
    return keep_under_cap


def main():
    text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
    tasks, correct_views, solved = parse(text)
    print(f"tasks parsed: {len(tasks)}; baseline solved outputs (kgmon): {len(solved)}")
    cuts = [("full (baseline)", keep_all), ("first half of views (non-transposed)", keep_first_half)]
    for cap in (900, 700, 600, 500):
        cuts.append((f"per-task cap {cap}s", make_time_cap(cap)))
    base_seconds = None
    for name, rule in cuts:
        generated, share, seconds = evaluate_cut(tasks, correct_views, solved, rule)
        if base_seconds is None:
            base_seconds = seconds
        hidden_hours = 2 * seconds / 4 / 3600
        print(f"{name:40s} still generated {generated:2d}/{len(solved)} | share kept {share:2d} | "
              f"GPU {seconds / 3600:5.1f} h ({100 * seconds / base_seconds:5.1f}%) | "
              f"240-task wall ~ {hidden_hours:4.1f} h")


if __name__ == "__main__":
    main()
