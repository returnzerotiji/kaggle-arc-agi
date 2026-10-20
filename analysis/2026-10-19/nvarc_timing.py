"""Read-only: where NVARC's time goes, per task, from the two public full-eval logs (defiaudit v38, immu4989).

Usage: python -I nvarc_timing.py <nvarc_eval_per_output.json> <defiaudit log> <immu4989 log>
Each log line is {"stream_name", "time", "data"}; per rank the events of one task are sequential:
training stats (TTT end, train_runtime) -> "decoding [...]" per batch of 4 views -> "scoring ..." per new grid ->
"finished KEY in Ts" or "timeout after Ts for puzzle KEY".
"""
import json
import re
import statistics
import sys

per_output = json.load(open(sys.argv[1]))
ENTRY = re.compile(r'"time":\s*([0-9.]+),\s*"data":\s*"((?:[^"\\]|\\.)*)"')


def parse(path):
    entries = json.load(open(path, encoding="utf-8", errors="replace"))
    tasks, current = {}, {}
    for entry in entries:
        t, data = float(entry.get("time", 0)), entry.get("data", "")
        for line in data.splitlines():
            m = re.search(r"\[Rank (\d)\] (.*)", line)
            if not m:
                continue
            rank, msg = int(m.group(1)), m.group(2)
            if msg.startswith("training stats for puzzle"):
                key = msg.split()[4].rstrip(":")
                runtime = float(re.search(r"'train_runtime': ([0-9.]+)", msg).group(1))
                current[rank] = key
                tasks[key] = {"ttt": runtime, "ttt_end": t, "batches": [], "scorings": 0, "rank": rank}
            elif msg.startswith("decoding") and rank in current:
                tasks[current[rank]]["batches"].append(t)
            elif msg.startswith("scoring") and rank in current:
                tasks[current[rank]]["scorings"] += 1
            elif msg.startswith("finished") or msg.startswith("timeout after"):
                nums = re.findall(r"[0-9a-f]{8}|[0-9]+\.[0-9]+", msg)
                key = re.search(r"[0-9a-f]{8}", msg).group(0)
                total = float(re.search(r"([0-9]+\.[0-9]+)s", msg).group(1))
                if key in tasks:
                    entry = tasks[key]
                    if msg.startswith("timeout"):
                        entry["timeout"] = total
                    else:
                        entry["total"] = total
                        entry["end"] = t
    return tasks


for run, path in (("defiaudit", sys.argv[2]), ("immu4989", sys.argv[3])):
    tasks = parse(path)
    share = per_output["runs"][run]["task_share"]
    rows = []
    for key, e in tasks.items():
        total = e.get("total")
        if total is None:
            continue
        infer = (e["end"] - e["ttt_end"]) if "end" in e else None
        solved = all(per_output["runs"][run]["outputs"][f"{key}_{i}"]["a1"] or per_output["runs"][run]["outputs"][f"{key}_{i}"]["a2"]
                     for i in range(per_output["tasks"][key]["m"]))
        rows.append({"key": key, "total": total, "ttt": e["ttt"], "infer": infer, "batches": len(e["batches"]),
                     "scorings": e["scorings"], "share": share.get(key), "timeout": "timeout" in e, "solved": solved,
                     "outputs": per_output["tasks"][key]["m"]})
    n = len(rows)
    tot = sum(r["total"] for r in rows)
    ttt = sum(r["ttt"] for r in rows)
    inf = sum(r["infer"] for r in rows if r["infer"] is not None)
    print(f"== {run}: {n} tasks; GPU-time {tot / 3600:.2f} h (= {tot / 4 / 3600:.2f} h on 4 GPUs); TTT {100 * ttt / tot:.0f} %, "
          f"decode+score {100 * inf / tot:.0f} %, other {100 * (tot - ttt - inf) / tot:.0f} %")
    print(f"   per task: total median {statistics.median(r['total'] for r in rows):.0f} s (p90 "
          f"{sorted(r['total'] for r in rows)[int(0.9 * n)]:.0f}), TTT median {statistics.median(r['ttt'] for r in rows):.0f} s, "
          f"decode+score median {statistics.median(r['infer'] for r in rows if r['infer']):.0f} s; scorings median "
          f"{statistics.median(r['scorings'] for r in rows):.0f}")
    timeouts = [r for r in rows if r["timeout"]]
    print(f"   1,200-s cap hit: {len(timeouts)} tasks, {sum(r['total'] for r in timeouts) / 3600:.2f} GPU-h "
          f"({100 * sum(r['total'] for r in timeouts) / tot:.0f} %), solved {sum(r['solved'] for r in timeouts)}: "
          + ", ".join(f"{r['key']}({r['total']:.0f}s,{r['batches']}b,share {r['share']:.2f})" for r in timeouts))
    for name, cond in (("share >= 0.5", lambda s: s >= 0.5), ("0.25-0.5", lambda s: 0.25 <= s < 0.5),
                       ("share < 0.25", lambda s: s < 0.25)):
        b = [r for r in rows if r["share"] is not None and cond(r["share"])]
        if b:
            print(f"   {name:13s}: {len(b):3d} tasks, solved {sum(r['solved'] for r in b):2d}, GPU-time {100 * sum(r['total'] for r in b) / tot:4.1f} %, "
                  f"decode+score {sum(r['infer'] for r in b if r['infer']) / 3600:.2f} GPU-h, median total {statistics.median(r['total'] for r in b):.0f} s")
