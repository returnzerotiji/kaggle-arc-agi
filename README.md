# ARC Prize 2026 — ARC-AGI-2 solver: development journal

This repository is the complete working history of our entry in the Kaggle competition
[ARC Prize 2026 — ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2) (Kaggle user `abijit111`).
It keeps the failed and abandoned experiments next to the ones that worked, because the decisions only make sense
with both.


## Results at a glance (updated 2026-11-23)

- **Final solver:** NVARC 2025, unchanged except one rule I added — an early stop that skips a task's 8 transposed
  views when, after the first 8 views, every output's vote share is at least 0.5
  (`kernels/nvarc-2026-early-stop/`, git `cd5d7c4`).
- **Public leaderboard draws:** unchanged baseline 26.39 % and 30.97 %; early-stop variant 28.06, 29.31, 30.97 and
  29.31 %. Identical runs vary by several points, so the leaderboard alone says little about the rule.
- **Evidence for the early stop:** replayed on two evaluation runs it lost 0 solves; estimated saving about 0.57
  GPU-hours per hidden run on 4×L4.
- **Closed experiments (each with a rule fixed in advance):** Qwen3.8-27B next to NVARC (E1/E2b, NO-GO: throughput
  and time fit), near-miss repair (E3, NO-GO: 0/13 recovered), re-ranking R1–R6 (all rejected), two-pass pooling
  (rejected), CPU program search (abandoned). Details: `EXPERIMENTS.md`, `LEDGER.md`.
- **Final private result (2026-12-04):** rank 1434, private score **22.78 %**, as team *Gradient Descenters* (2 members;
  every commit in this repository is mine). The private score is well below the public 30.97 %: the 120-task public set
  overstated what this NVARC-based pipeline does on the full hidden set.

## What I built vs what NVARC provides

| NVARC 2025 (Ivan Sorokin, Jean-François Puget — Apache-2.0) | This repository (my work) |
|---|---|
| fine-tuned Qwen3-4B checkpoint, per-task LoRA test-time training, DFS generation, augmentation re-scoring, `kgmon` selection | 2026 port (data path, model-directory resolver), the early-stop rule, pre-registered experiment design and ledger, official-metric scorer and tests, log/candidate analysis tools, notebook builders and verifiers |

Development was AI-assisted (Claude Code); the experiment rules, go/no-go decisions and their reasons are recorded in
`LEDGER.md`. Third-party assets and licences: `THIRD_PARTY.md`. My own code is licensed under Apache-2.0 (`LICENSE`).

## The problem in one paragraph
Each ARC task shows a few input→output grid pairs (grids up to 30×30, 10 colours) and asks for the output of one or
more new inputs. A notebook gets two attempts per test output, runs **offline** on Kaggle (4× NVIDIA L4, ≤ 12 h) over
240 hidden tasks, and is scored on the fraction of outputs predicted exactly. The public leaderboard uses 120 of the
240 tasks; the final ranking uses the other 120. The published public scores are a per-task average (each task
counts equally, split across its outputs) — `tools/score_submission.py` reports that metric.

## Current solver: NVARC 2025, unchanged algorithm (`kernels/nvarc-baseline-2026/`)
NVARC won ARC Prize 2025 (24.03 % private). Its pipeline, per task, on one L4 each (4 tasks in parallel):

1. **Model**: `qwen3_4b_grids15_sft139`, a Qwen3-4B fine-tuned by the NVARC authors on about 100,000 synthetic
   and real ARC puzzles (3.2 M augmented samples, NVARC paper Table 1); grids are written as digit tokens.
2. **Test-time training**: a fresh LoRA adapter (rank 256) is trained for one epoch on 128 augmented copies of the
   task's own examples (8 rotations/flips × 16 colour permutations, shuffled example order).
3. **Generation**: 16 augmented views of each test input are decoded with a batched depth-first search that keeps
   every complete grid whose total probability is ≥ 0.2.
4. **Re-scoring**: each distinct candidate grid is scored by the adapted model under 8 rotations/flips.
5. **Selection** (`kgmon`): rank by number of times generated minus mean augmentation NLL; the top two are the
   attempts.

Our only changes to the original notebook: the 2026 data path and a model-directory resolver (Kaggle changed where
models are mounted). `tools/make_nvarc_2026_baseline.py` rebuilds it and checks the code is identical to the public
notebook that scored 33.89. Provenance and licences: `THIRD_PARTY.md`.

## Results so far
| What | Score | Notes |
|---|---|---|
| Hidden set, public leaderboard (submission 57268782, 2026-10-16) | **26.39 %** | rank 1849/3005 on 2026-10-18; identical NVARC copies by others score 26.9–32.2 across reruns, so this is a low draw, not a bug |
| Public evaluation set, 3 independent NVARC runs | 27.36 / 28.33 / 29.86 % | **contaminated**: NVARC's training data includes puzzles generated from these tasks' descriptions; use only for relative comparisons |

## What we tried (details and numbers in `EXPERIMENTS.md`)
| Experiment | Idea | Outcome |
|---|---|---|
| E1 (2026-10-16) | Add Qwen3.8-27B (a reasoning LLM) next to NVARC | measured 362–460 tokens/s on 4×L4 — too slow for the planned ensemble: **NO-GO** |
| Reranking R1–R6 | Better choice of the two attempts among NVARC's candidates | tested on public candidate dumps with pre-registered rules: **all rejected** |
| NVARC+ | Two half-cost NVARC passes with different seeds, pooled | no gain in simulation: **rejected** |
| D1 | Send small-output tasks to the reasoning LLM | cross-validated gain only +0.6 to +1.7 pts: **demoted** |
| D2 | Repair NVARC's near-miss answers | cheap repairs gave 0 new solves: **demoted** to a GPU-only probe |
| D3 | CPU program search (icecuber) | 3/172 eval outputs, 0 usable gain: **abandoned** |
| D4 / E2b | NVARC and a reasoning LLM answering the same tasks (nearly uncorrelated on eval) | **next**, pre-registered, not run |

The reasoning behind each decision: `notes/phase1_research.md` (start), `notes/2026-10-18_research_review.md`.

## Repository map
| Path | Contents |
|---|---|
| `kernels/` | Kaggle notebooks exactly as pushed: our baseline (`nvarc-baseline-2026`, the submission), experiments (`e1-qwen-throughput`, `e2b-qwen-canary`, `e2b-qwen-budget-curve`: Qwen/vLLM, closed NO-GO, never part of the submission — `tests/test_submission_isolation.py`), and unchanged third-party originals for reference |
| `tools/` | scoring (official metric), log analysis, reranking on candidate dumps, notebook builders and verifiers |
| `tests/` | unit tests for the scorer |
| `analysis/<date>/` | one-off analyses with a README listing inputs, commands and results |
| `notes/` | research notes: hypotheses, method, results, conclusions |
| `reference/` | evidence: our run logs (`e1/`), outputs of public notebooks we analysed (with provenance) |
| `EXPERIMENTS.md` · `LEDGER.md` · `THIRD_PARTY.md` | experiment record · chronological engineering log · licences |
| `data/`, `runs/` | git-ignored: competition data (may not be redistributed) and local run outputs |

## Reproducing
1. Python 3.12 environment for the local tools: `uv venv .venv` then `uv pip install -r requirements.txt`.
2. Kaggle API credentials in your user profile (`~/.kaggle/kaggle.json`, never in this repository); accept the
   competition rules on Kaggle; download the data: `kaggle competitions download -c arc-prize-2026-arc-agi-2`
   and unzip it into `data/arc-prize-2026/`.
3. Tests: `python -m pytest -q` (tests that need the competition data are skipped, with a message, until step 2
   is done). Re-score a submission:
   `python tools/score_submission.py <submission.json> data/arc-prize-2026/arc-agi_evaluation_challenges.json data/arc-prize-2026/arc-agi_evaluation_solutions.json`.
4. Reranking experiment: download the candidate dumps named in `analysis/2026-10-18/README.md`, then
   `python -I tools/rerank_candidates.py data/arc-prize-2026 <dump folder A> <dump folder B>`.
5. Solvers run only on Kaggle: `kaggle kernels push -p kernels/nvarc-baseline-2026` (uses your GPU quota; the
   4×L4 machine counts double), then submit the notebook version from the Kaggle UI.

## How to read the history
Commits are in the order the work was committed. Work from 2026-10-16 was committed that day. Work done on
2026-10-18 before the first checkpoint was committed afterwards in topic-sized commits dated 2026-10-18 — nothing is
back-dated. `LEDGER.md` maps every commit to what was done, when, and at what compute cost.

## Rules this repository follows
Competition rules (ARC-AGI-2, read 2026-10-18): no private sharing of competition code outside the team; publicly
shared code must also be shared on Kaggle and is then deemed open-source licensed; competition data must not be
redistributed. The plan (owner's decision) is therefore to keep this repository private until the competition's
final submission deadline (2026-11-02 23:59 UTC). It contains no competition data, credentials or model weights, and
lists third-party material in `THIRD_PARTY.md` (three web/document copies are marked PRIVATE ONLY and must be removed
before any public release). Licence for our own code: not chosen yet.
