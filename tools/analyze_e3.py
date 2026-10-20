"""E3 decision from a run's e3_results.json, recomputed with the probe's own pre-registered verdict() (the kernel's
summary is only compared, not trusted).

Usage: python tools/analyze_e3.py reference/e3/e3_results.json
"""
import argparse
import importlib.util
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PROBE = os.path.join(ROOT, "kernels", "e3-repair-probe", "e3_repair_probe.py")


def load_probe():
    spec = importlib.util.spec_from_file_location("e3_probe", PROBE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def analyze(results):
    probe = load_probe()
    targets = [tuple(target) for target in results["config"]["targets"]]
    summary = probe.verdict(results["records"], targets)
    return summary, summary == results.get("summary")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results")
    args = parser.parse_args()
    with open(args.results) as handle:
        results = json.load(handle)
    summary, same = analyze(results)
    print(f"{'output':12s} {'role':9s} {'cells off':>9s} {'localised':>9s} {'ranks':>12s} {'truth col':>10s} "
          f"{'preferred':>9s} {'recovered':>9s} {'changed':>7s} {'R s':>6s}")
    for r in sorted(results["records"], key=lambda r: (r["role"], r["key"])):
        if "error" in r:
            print(f"{r['key']:12s} {r['role']:9s} ERROR {r['error'][:80]}")
            continue
        rep = r["repair"]
        print(f"{r['key']:12s} {r['role']:9s} {len(r.get('wrong_cells', [])):9d} {str(r.get('localised', '-')):>9s} "
              f"{str(r.get('wrong_cell_confidence_ranks', '-')):>12s} {str(r.get('truth_colour_ranks', '-')):>10s} "
              f"{str(r.get('preferred', '-')):>9s} {str(rep['recovered']):>9s} {str(rep['changed']):>7s} "
              f"{rep['seconds']:6.1f}")
    print("tasks:", {t: {k: v for k, v in info.items() if k in ("ttt_seconds", "seconds", "skipped", "error")}
                     for t, info in results.get("tasks", {}).items()})
    print("worker errors:", [e.get("error") for e in results.get("worker_errors", [])])
    print("DECISION:", summary["decision"], "| criteria", summary["criteria"], "| values", summary["values"],
          "| missing", summary["missing"], "| kernel summary identical:", same)


if __name__ == "__main__":
    main()
