"""The final submission is NVARC alone (owner, 2026-10-19, after E2b's NO-GO). The Qwen/vLLM experiment kernels
(e1-qwen-throughput, e2b-qwen-canary, e2b-qwen-budget-curve) stay in the repository but must never become a dependency
of the submission notebook: no reference in its code, and no attached dataset, model or kernel of theirs."""
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SUBMISSIONS = [os.path.join(ROOT, "kernels", name) for name in ("nvarc-baseline-2026", "nvarc-2026-early-stop")]
FORBIDDEN = re.compile(r"vllm|qwen3[._-]?8|qwen3_5|e2b[-_]qwen|e1[-_]qwen|wheelhouse|mikedan7|driessmit1|keithtyser",
                       re.IGNORECASE)


@pytest.mark.parametrize("SUBMISSION", SUBMISSIONS, ids=os.path.basename)
def test_submission_kernel_has_no_qwen_or_vllm_dependency(SUBMISSION):
    metadata = json.load(open(os.path.join(SUBMISSION, "kernel-metadata.json")))
    attached = metadata["dataset_sources"] + metadata["kernel_sources"] + metadata["model_sources"]
    assert not [source for source in attached if FORBIDDEN.search(source)]
    assert metadata["model_sources"] == ["sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1"]
    notebook = json.load(open(os.path.join(SUBMISSION, metadata["code_file"]), encoding="utf-8"))
    code = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    assert not sorted(set(FORBIDDEN.findall(code)))
