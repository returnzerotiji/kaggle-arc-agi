# Third-party code, models, data and documents

Every external asset this project uses, where it comes from, its licence, and whether a copy is stored in the
repository. "Checked" dates are when the licence was read at the source. Status **PRIVATE ONLY** means the copy has
no licence that allows redistribution: it may stay in a private repository but must be removed from the published
history (and replaced by a link) before the repository is ever made public.

## Code

| Asset | Source | Licence (checked) | In repo? | Role |
|---|---|---|---|---|
| NVARC 2025 solution notebook (Ivan Sorokin, Jean-François Puget) | Kaggle `sorokin/arc2-qwen3-unsloth-flash-lora-batch4-queue` | Apache 2.0, public Kaggle notebook (2026-10-16) | yes, unchanged: `kernels/original-nvarc-sorokin/` | basis of our baseline |
| Our baseline `kernels/nvarc-baseline-2026/` | derived from the notebook above by `tools/make_nvarc_2026_baseline.py` | Apache 2.0 (derivative); changes: data path, model-directory resolver | yes | submitted solver |
| "Failed in AIMO" (Koushik Rudra) | Kaggle `koushikrudra/failed-in-aimo` | Apache 2.0, public Kaggle notebook (2026-10-16) | yes: `kernels/reference-failed-in-aimo-latest-v2/`, `reference/nvarc-2026-public/failed-in-aimo.code.py` | reference for verifying the baseline |
| NVARC GitHub repository | `github.com/1ytic/NVARC` | **no licence** (2026-10-18) | no | not used |
| unsloth wheels | Kaggle `sorokin/pip-install-unsloth-flash-patch` (unsloth is Apache-2.0) | Apache 2.0 | no (attached at run time) | TTT runtime |
| vLLM 0.19.0, torch 2.10, flashinfer | Kaggle dataset `driessmit1/arc3-vllm-h100-wheelhouse-v3` (PyPI wheels); dataset licence declared "other" (2026-10-18) | each package's own licence (vLLM Apache-2.0, torch BSD-3) | no | E1, E2b serving |
| transformers 5.8.0, huggingface_hub 1.5.0 wheels | Kaggle dataset `keithtyser/taaf-duck-qwen38-serving-v1`; dataset licence declared "unknown" (2026-10-18) | the two wheels are Apache-2.0 PyPI packages, used only if their SHA-256 equals PyPI's digest; nothing else in the dataset is read | no | E1, E2b serving |
| icecuber (Johan S. Wind) | `github.com/top-quarks/ARC-solution` | MIT (2026-10-18) | no (built locally for the D3 test) | analysis only |
| ARC Prize benchmarking harness prompt (`src/arc_agi_benchmarking/prompts/system_prompt.txt`, 526 bytes) | `github.com/arcprize/arc-agi-benchmarking` | MIT (2026-10-18) | yes: the template text in the E2b kernels and `tests/test_e2b_v2.py` | E1/E2b prompt |
| kaggle CLI / kagglesdk, numpy, requests, pytest | PyPI | Apache-2.0 / Apache-2.0, BSD-3, Apache-2.0, MIT | no (`requirements.txt`) | local tooling |

## Models (never stored in the repository)

| Model | Source | Licence | Used by |
|---|---|---|---|
| `qwen3_4b_grids15_sft139` (NVARC) | Kaggle model `sorokin/qwen3_4b_grids15_sft139`, base Qwen3-4B | Apache 2.0 (2026-10-16) | baseline |
| Qwen3.8-27B-FP8 | `Qwen/Qwen3.8-27B-FP8`, Kaggle mirror `mikedan7/qwen3-8-27b-fp8-official` (81/81 files verified byte-identical in E1) | Apache-2.0 (2026-10-16) | E1, planned E2b |

## Data (never stored in the repository)

| Data | Source | Terms |
|---|---|---|
| ARC Prize 2026 competition files | `kaggle competitions download -c arc-prize-2026-arc-agi-2` (requires accepting the rules) | Rules §4: participants must not redistribute the Competition Data to non-participants → `data/` is git-ignored |
| ARC-AGI-2 public training and evaluation tasks | `github.com/arcprize/ARC-AGI-2` | Apache-2.0 (2026-10-18) |
| NVARC candidate dumps of public notebooks `defiaudit/arc-agi2-lb33-89-minimal-perfpatch`, `immu4989/arc26-adaptation-integrity-paper`, `dragoctlin/arc-selection-stability-vs-likelihood` | Kaggle notebook outputs | Apache 2.0 notebooks; not stored (download steps in `analysis/2026-10-18/README.md`) |

## Evidence copies under `reference/`

| File(s) | Origin | Status |
|---|---|---|
| `reference/nvarc-2026-public/reproduce-nvarc-full-eval.log.txt`, `reference/rokaiya-output/*` | Kaggle `rokaiyasomapti/reproduce-nvarc-2025-results` outputs | Apache 2.0 notebook output, kept with attribution (`reference/rokaiya-output/PROVENANCE.md`) |
| `reference/nvarc-2026-public/dragoctlin-selection-40task.log.txt` | Kaggle `dragoctlin/arc-selection-stability-vs-likelihood` output log | Apache 2.0 notebook output, kept with attribution |
| `reference/hf_qwen3.8-27b-fp8_tree*.json` | Hugging Face API file listing (names, sizes, hashes) | factual metadata, kept |
| `reference/e1/*` | our E1 run | ours |
| `reference/NVARC_solution_ARC-AGI-2_2025.pdf` | NVARC paper, authors' Google Drive link from arcprize.org | **PRIVATE ONLY** (no licence) |
| `reference/arcprize_qwen3.8-27b_results.html`, `.txt` | copy of arcprize.org/results/alibaba-qwen3-8-27b | **PRIVATE ONLY** (website copy); replace with a derived per-task table + link |
| `reference/huikang_arc2_history_2026-10-16.html` | copy of arc3.huikang.dev leaderboard-history page | **PRIVATE ONLY** (website copy); replace with derived statistics + link |

Forum posts and the competition rules are quoted only briefly, with attribution, in `notes/` and `EXPERIMENTS.md`.

## Before any public release (checklist)
- Done for publication (2026-11-23): the three PRIVATE ONLY copies were removed from the published history; sources are linked in the table above.
- Apache 2.0 §4: ship a copy of the Apache 2.0 licence with the third-party notebooks and outputs we redistribute
  (`kernels/original-nvarc-sorokin/`, `kernels/reference-failed-in-aimo-latest-v2/`, `reference/rokaiya-output/`,
  `reference/nvarc-2026-public/`), and add a "modified by" notice to `kernels/nvarc-baseline-2026/` describing our
  changes (data path, model-directory resolver).
- A prize-eligible solution must be reproducible from openly licensed parts: rebuild the two serving wheel sets from
  PyPI with pinned versions instead of relying on the "other"/"unknown"-licensed Kaggle datasets.
- Choose and add a licence for our own code (competition rule: winners license code under CC-BY 4.0).
