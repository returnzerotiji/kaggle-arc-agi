# Experiment log

Metric = official Kaggle metric: solved test outputs / total test outputs (either of 2 attempts exact).
Local validation = 120 public evaluation tasks (172 outputs). Public LB ≈ 50 % of the 240 hidden tasks.

## Baseline: NVARC 2025 (Qwen3-4B `sorokin/qwen3_4b_grids15_sft139` + per-task LoRA TTT + DFS + augmentation scoring)

### Licences and rules (verified 2026-10-16 on kaggle.com / huggingface.co)
- Checkpoint `sorokin/qwen3_4b_grids15_sft139` (transformers/bfloat16/1, 7.27 GB): **Apache 2.0**.
- Base model Qwen3-4B: **apache-2.0**. Notebooks (NVARC original, "Failed in AIMO"): **Apache 2.0**.
- Rules: "External data, freely & publicly available, is allowed, including pre-trained models"; winners
  must license under CC BY 4.0 with open-source system, model and weights (OSI Open Source AI definition);
  publicly shared competition code is deemed OSI-licensed; open-source code used must be OSI-licensed.

### Measurements (CPU only, from public logs; tools in `tools/`)
| Evidence | Value | Source |
|---|---|---|
| 2025 private LB (official NVARC notebook) | 24.44 | kaggle.com/code/sorokin/arc2-qwen3-unsloth-flash-lora-batch4-queue |
| 2026 public LB, verbatim copies (≥10 runs) | 30.97 – 33.89 | Kaggle Code tab |
| Local eval, default selector `score_kgmon` | **45/172 = 26.16 %** | rokaiya full-eval log, `analyze_nvarc_log.py` |
| Local eval, `score_full_probmul_3` | 47/172 = 27.33 % | same log |
| Oracle (correct grid generated anywhere) | 55/172 = 31.98 % | same log |
| Independent run, 40 shared tasks (kgmon) | rokaiya 17 vs dragoctlin 18, 17 in common | `compare_runs.py` |
| **Independent re-score of the run's actual `submission.json`** (our scorer) | **45/172 = 26.16 %**, 0 format problems, solved set identical to log; **5 outputs solved only by attempt_2** | `kaggle kernels output rokaiyasomapti/reproduce-nvarc-2025-results`, `tools/score_submission.py` |
| Runtime, 120 eval tasks | 20.7 GPU-h = 5.2 h on L4×4 (mean 620 s/task) | rokaiya log |
| Simulated 240-task hidden run | all tasks start; ~10.4 h of 11.6 h | `analyze_nvarc_log.py` |

### Why 55 generated-correct outputs become 45 selected (`ranking_failure_analysis.py`)
All 10 misses: the correct grid is a **minority** answer — found in 1–4 of 16 views (median 2; hits median 8)
with a **high augmentation NLL** (median 6.75 vs 2.97 for hits), among more distinct candidates (median 9 vs 7).
No timeouts involved. 3 misses had near-certain generation in one view (best beam NLL 0.020 / 0.042 / 0.079).
Wrong candidates' scores are not in the log → exact margins need candidate files (harvest run).

### Selector comparisons (paired, identical candidates)
| Selector | rokaiya 120 tasks (172 out) | dragoctlin 40 tasks (62 out) | vs kgmon |
|---|---|---|---|
| kgmon (default) | 45 | 18 | — |
| probmul_3 | 47 | 18 | +2 / −0 (weak evidence) |
| stability / stability_consensus / worst_case (dragoctlin) | — | 16 / 17 / 16 | **−2 / −1 / −2 (rejected)** |
NVARC paper §3.4: after the deadline the authors found count + mean log-prob (= kgmon) the best selector.
Decision: keep kgmon; revisit only with candidate-level data.

### Contamination (NVARC paper, reference/NVARC_solution_ARC-AGI-2_2025.pdf)
Training data includes synthetic puzzles generated from descriptions of **all 120 public evaluation puzzles**
(§2.1, Table 1 "NVARC full"). Local eval is therefore not a clean estimate; authors report it still tracked
the public LB (eval 30 → public 29.72). Use local eval for *relative* comparisons only.

### Harvest patch verification (`verify_harvest_patch.py`, run on reconstructed notebook — rerun on pulled original)
1 cell changed (starter.py) + 1 cell added; rerun queue identical (240 tasks, same order); commit queue 4 → 120;
archive cell no-op in rerun mode; evaluation solutions read only in final cell's non-rerun branch;
TTT samples (480 checked) contain train pairs only. ALL PASS.

## Submissions log
| Date (UTC) | Kaggle ref | Notebook | Content | Public | Private |
|---|---|---|---|---|---|
| 2026-10-16 12:19 | 57268782 | abijit111/nvarc-baseline-2026 v2 | **Fallback baseline**: sorokin NVARC + 2026 data path + model-path resolver (Kaggle moved model mounts to `/kaggle/input/models/…`; v1 failed on the old path). Smoke run 2.5/4 tasks, submission.json 0 format problems | pending | — |

## Pre-registered ranking hypotheses (written 2026-10-16, BEFORE any candidate-level data exists)

Upper bounds come from the 10 kgmon misses in the rokaiya run (table in `ranking_failure_analysis.py`).
"Needs candidates" = needs every candidate's beam scores, 8 per-augmentation NLLs and grid (harvest run).

| ID | Rule change vs kgmon | Needs candidates? | Upper bound on eval | Notes |
|---|---|---|---|---|
| R1 | add peak-confidence term (best beam NLL of the grid) | yes | +3 (7ed72f31_0, b6f77b65_0, eee78d87_0) | wrong winners may also have low beam NLL |
| R2 | median / trimmed mean of the 8 augmentation NLLs instead of mean | yes (per-aug scores) | +10 | all misses have high mean aug NLL (4.2–19.0) |
| R3 | count − α·meanNLL, α ∈ {0.5, 2.0} only | yes | +10 | highest overfitting risk |
| R4 | drop candidates using colours absent from test input + train outputs | partial: top-2 grids from submission.json | ≤ misses whose wrong top-2 break the rule | rule rejects 0/1,248 true answers |
| R5 | attempt_2 = best candidate that differs from attempt_1 by > 2 cells | partial: submission.json | unknown | targets near-duplicate top-2 pairs |
| R6 | probmul_3 | already measured | +2/−0 (172), 0/0 (62) | NVARC authors chose kgmon |
| — | shape filter | — | — | **rejected**: removes 2 of 45 kgmon solves (38007db0) |

**Evaluation protocol (fixed in advance):**
1. Paired per-output wins/losses vs kgmon on identical candidates (no generation noise).
2. Accept only if net ≥ +3 outputs, ≤ 1 loss, and net > 0 in both halves of a fixed 2-fold task split
   (fold = first hex digit of task id < 8).
3. At most 2 pre-specified parameter values per rule; no grid search on eval.
4. Contamination guard: the model trained on eval-derived puzzles, so absolute confidences are inflated →
   prefer relative/rank features; report gains separately for outputs whose winner has beam NLL < 0.05.
5. Leaderboard is a safety check only: rerun noise is ±2–4 pts (forum 748895), so ±1–2 pt effects are invisible.
Realistic expectation: +0 to +3 outputs on eval (≤ +1.7 pts); hidden-test effect similar or smaller.

## Strategy facts gathered 2026-10-16 (CPU)
- ARC Prize verified leaderboard (2026-08-14): **Qwen3.8-27B (open weights) ARC-AGI-2 42.4 %** at $0.447/task — far
  beyond a 12 h 4×L4 budget for 240 tasks. Within Kaggle limits: public 27B program-synthesis agent
  (madarshbb/arc-qwen-3-8-27b-agent) **15.69** verified; forum claims 21.5 and 26.81.
- Forum: user reports Qwen3.8-27B ~80 % on the 120 public eval tasks vs ~27 % LB → eval set is
  **heavily contaminated for Qwen3.8**; only the LB can measure a 27B component.
- Forum 748895: fine-tuning NVARC on 342K new synthetic examples gave no LB gain (27.9–30.8, noise ±2–4).
- Forum 749415/749756: heavier TTT/search configs hit timeouts → 24–28 (below baseline).

## Qwen3.8-27B investigation (2026-10-16, CPU only)

**Identity / licence / weights (verified):** `Qwen/Qwen3.8-27B` (HF, apache-2.0), arch `Qwen3_5ForConditionalGeneration`,
dense 27B VLM, 64 layers = 48 Gated-DeltaNet + 16 full-attention (4 KV heads × 256), 262k context,
`reasoning_effort` ∈ {xhigh, medium, low}. Official FP8: `Qwen/Qwen3.8-27B-FP8` (81 files, 30,890,049,597 B).
Kaggle mirror `mikedan7/qwen3-8-27b-fp8-official` (PyTorch/hf-fp8/1): unmodified, pinned to revision 017b9c7…,
same byte count; E1 re-verifies all 81 files (67 sha256 + 14 git-blob sha1, embedded). Rules: Apache-2.0
open weights, publicly available → compatible (internet off: weights attached as Kaggle model).
vLLM: `driessmit1/arc3-vllm-h100-wheelhouse-v3` (vllm 0.19.0 / torch 2.10.0 / flashinfer 0.6.6, py3.12, 174 PyPI
wheels) in an isolated venv. Rejected `keithtyser/taaf-duck-qwen38-serving-v1` overlay (licence Unknown, pickles).

**ARC Prize verified (semi-private v2):** xhigh 42.4 % ($0.447/task), low 22.8 % ($0.238), medium 13.2 % ($0.286),
none 1.5 % ($0.059). ⇒ ≈ 152k (xhigh) / 70k (low) reasoning tokens per task for 2 attempts.

**Complementarity on 120 public eval tasks** (ARC Prize per-task table × NVARC rokaiya log, task fully solved;
`tools/complementarity_qwen_nvarc.py`): NVARC 30; Qwen xhigh 40 (both 12, only-Qwen 28, union 58);
Qwen low 19 (both 8, only-Qwen 11, union 41). Qwen's public-eval rate (33 % xhigh) is below its semi-private
rate (42 %) → no sign of eval contamination under the official harness.

**Time:** 588 real hidden-set NVARC-family submissions (score 30–34) ran median 10 h 49 m, p90 11 h 38 m
(arc3.huikang.dev history) → only ~1 h slack: Qwen needs NVARC cut. `simulate_nvarc_cuts.py` (rough):
cap 700 s/task frees ~2–3 h, keeps 42/45 correct generations (share kept 40/45).

**E1 (smallest useful experiment, `kernels/e1-qwen-throughput/`)**: commit run, L4×4, ≤ 65 min wall
(≈ ≤ 2.2 h quota). Pre-registered tasks (`reference/e1_task_selection.json`): 12 low (8 ARC-Prize-low-solved &
NVARC-unsolved + 4 unsolved by all), 4 xhigh (xhigh-only & NVARC-unsolved); 25 requests, pass@1.
Measures: hash check, install/load time, aggregate tok/s (vLLM /metrics), tokens/request, reproduction.

**Ensemble go/no-go rule (fixed before E1):** with NVARC capped at 700 s (est. −2.5 pts) and ~2.9 h of Qwen,
expected gain ≈ 0.009·T pts (low) or 0.011·T pts (xhigh) for T tok/s, minus ~3 pts costs.
GO to build the ensemble only if **T ≥ 500 tok/s** at 16 concurrent requests **and** our setup reproduces
ARC Prize (≥ 4/8 low-solved tasks and ≥ 2/4 xhigh tasks at pass@1). Otherwise NO-GO.

## E1 results (2026-10-16 12:20–13:11 UTC, abijit111/e1-qwen-throughput v1; `tools/analyze_e1.py`)
- Setup: weights **81/81 byte-identical** to official (74 s); transformers-5.8.0 + huggingface_hub-1.5.0 PyPI hashes ok;
  vllm 0.19.0 / torch 2.10.0+cu128 / transformers 5.8.0; install 3.4 min + server start 7.3 min = **10.7 min**;
  server option set 0 (fp8 KV, language-only, MTP ×2; mean acceptance length ~2.8–3.0).
- Memory: 21.9 / 23.0 GB per L4 (gpu-memory-utilization 0.90); KV cache 361,600 tokens = 17× 64k-token requests;
  **peak KV use 42 % at 16 running** → room for ~2× more concurrency (untested).
- Throughput (vLLM /metrics): **~420–460 tok/s** at 16 running early, ~380–400 later; **362 tok/s** steady (≥ 8 running);
  301 tok/s overall incl. tail.
- Low effort, pass@1: **5/20 outputs** correct (1ae2feb7 ×3, 136b0064, 65b59efc_1); reproduced **3/8** ARC-Prize-low tasks
  (any output), 2/8 fully; 0/4 unsolved-by-all. Tokens/request min 8.3k, median 28.3k, max 46.5k, none truncated.
- XHigh: 1/5 outputs finished (3dc255db ✓, 35.7k tokens); 4 cut by the 40-min cap — **design flaw**: xhigh requests
  queued behind 16 low requests (max-num-seqs 16), so xhigh accuracy/tokens are not measured.
- Quota: ~1.76 GPU-h (≈ 53 min on L4×4).
- **Pre-registered rule: NO-GO** (T 362–420 < 500; reproduction 3/8 < 4/8; xhigh 1/4 < 2/4 confounded).
- Projection at measured values: NVARC capped at 700 s → ~8.7 h, Qwen ~2.7 h → low ≈ 130 attempts, gain ≈ +2.0 pts;
  xhigh ≈ 99 attempts, gain ≈ +2.6 pts; minus NVARC cap ≈ −1.7 and attempt_2 displacement ≈ −1.5 → **net ≈ −1.2 / −0.6 pts**.
  Optimistic unmeasured case (~600 tok/s at 32 concurrent, reproduction 0.6) → net ≈ +2 pts, within LB noise ±2–4.

## Rejected hypotheses
- Hidden-run time starvation — rejected (simulation: all 240 tasks start, ~1.2 h spare).
- Stability-based re-ranking (public notebook by dragoctlin) — measured −1 to −2 outputs vs kgmon.
- TRM ensemble with 4B model — NVARC paper: 27.22 → 27.22 (no gain).
