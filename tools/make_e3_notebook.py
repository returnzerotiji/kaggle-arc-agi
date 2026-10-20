"""Write kernels/e3-repair-probe/e3-repair-probe.ipynb: NVARC's own notebook pattern with E3's probe in place of
NVARC's decoder and starter. Cells: `!pip uninstall -y tensorflow`, NVARC's arc_loader.py and arc_solver.py cells copied
byte-identical from the submission notebook (kernels/nvarc-baseline-2026), `%%writefile e3_repair_probe.py` with
kernels/e3-repair-probe/e3_repair_probe.py, then `python e3_repair_probe.py` with NVARC's environment variables.
Run after every change to the probe; tests/test_e3_probe.py checks the notebook matches. The submission notebook is
only read.
"""
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BASELINE = os.path.join(ROOT, "kernels", "nvarc-baseline-2026", "nvarc-baseline-2026.ipynb")
PROBE = os.path.join(ROOT, "kernels", "e3-repair-probe", "e3_repair_probe.py")
NOTEBOOK = os.path.join(ROOT, "kernels", "e3-repair-probe", "e3-repair-probe.ipynb")
RUN = ("!UNSLOTH_DISABLE_STATISTICS=1 TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas OMP_NUM_THREADS=12 "
       "python e3_repair_probe.py")


def cell(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(keepends=True)}


def baseline_cell(notebook, filename):
    sources = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    found = [s for s in sources if s.startswith(f"%%writefile {filename}\n")]
    assert len(found) == 1, filename
    return found[0]


def build():
    with open(BASELINE, encoding="utf-8") as handle:
        baseline = json.load(handle)
    with open(PROBE, encoding="utf-8") as handle:
        probe = handle.read()
    cells = [cell("!pip uninstall -y tensorflow"),
             cell(baseline_cell(baseline, "arc_loader.py")),
             cell(baseline_cell(baseline, "arc_solver.py")),
             cell("%%writefile e3_repair_probe.py\n" + probe),
             cell(RUN)]
    return {"cells": cells, "metadata": baseline["metadata"], "nbformat": baseline["nbformat"],
            "nbformat_minor": baseline["nbformat_minor"]}


if __name__ == "__main__":
    with open(NOTEBOOK, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(build(), handle, indent=1, ensure_ascii=False)
        handle.write("\n")
    print(f"wrote {NOTEBOOK}")
