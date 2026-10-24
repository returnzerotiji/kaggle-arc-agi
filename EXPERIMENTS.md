# Experiment log

Metric = official Kaggle metric: **mean over tasks** of the fraction of the task's test outputs solved (either of 2
attempts exact). Corrected 2026-10-18: all 223 distinct public-LB scores fit 120 tasks × multiples of 1/12 and no
per-output denominator; NVARC's own validator also adds 1/len(outputs). Per-output counts below (e.g. 45/172) are
kept for paired comparisons; the official value of that run is 27.36 % (`tools/score_submission.py` now prints both).
Local validation = 120 public evaluation tasks (172 outputs). Public LB = 120 of the 240 hidden tasks.

## STATUS 2026-10-20: engineering LOCKED — daily submission phase (owner's decision)
- Final, frozen solver: **`abijit111/nvarc-2026-early-stop` version 1** (git `cd5d7c4`, `kernels/nvarc-2026-early-stop/`) —
  NVARC 2025 unchanged except the early stop below. No further engineering on this project.
- Daily protocol: once every 24 h, submit exactly this kernel version, only when the previous submission is no longer
  pending (one pending submission per team, reported); log each row in the Submissions log and LEDGER.md:
  `kaggle competitions submit arc-prize-2026-arc-agi-2 -k abijit111/nvarc-2026-early-stop -v 1 -f submission.json -m "daily draw <date>"`
- Why: identical NVARC runs differ by several points (ours: 26.39 and 30.97); the final score is the best of the up to
  2 selected submissions, so more independent draws raise the expected final result. Before the final deadline
  (2026-11-02 23:59 UTC) select the 2 best public scores (Kaggle auto-selects if none are chosen). Entry / team-merger
  deadline 2026-10-26 23:59 UTC.
- Closed with evidence: Qwen3.8 hybrid (E2b NO-GO), reranking (R1–R6), pooling (NVARC+), near-miss repair (E3 NO-GO),
  search / TTT expansion (no runtime left), empty-slot fallback (skipped by the owner).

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
| 2026-10-16 12:19 | 57268782 | abijit111/nvarc-baseline-2026 v2 | **Fallback baseline**: sorokin NVARC + 2026 data path + model-path resolver (Kaggle moved model mounts to `/kaggle/input/models/…`; v1 failed on the old path). Smoke run 2.5/4 tasks, submission.json 0 format problems | **26.39** | — |
| 2026-10-19 05:22 | 57383675 | abijit111/nvarc-baseline-2026 v2 (Kaggle code = commit 9fdd31e, verified) | Unchanged rerun: independent draw 2 for the two-final-submission strategy (owner, 2026-10-19) | **30.97** (+4.58 over draw 1, identical code) | — |
| 2026-10-20 03:49 | 57420756 | abijit111/nvarc-2026-early-stop v1 (git cd5d7c4) | Frozen gold standard (NVARC + early stop): daily draw 1 of the submission phase | **28.06** | — |
| 2026-10-21 02:17 | 57461566 | abijit111/nvarc-2026-early-stop v1 (git cd5d7c4) | daily draw Oct 21 | **29.31** | — |
| 2026-10-22 11:09 | 57522166 | abijit111/nvarc-2026-early-stop v1 (git cd5d7c4) | daily draw Oct 22 | **30.97** | — |
| 2026-10-23 04:41 | 57549370 | abijit111/nvarc-2026-early-stop v1 (git cd5d7c4) | daily draw Oct 23 | **29.31** | — |
| 2026-10-24 01:27 | 57578177 | abijit111/nvarc-2026-early-stop v1 (git cd5d7c4) | daily draw Oct 24 | pending | — |

**Reading of 26.39 (2026-10-18):** rerun noise, not a defect. Our code = Failed-in-AIMO V1 + data path + model resolver.
Of ~830 hidden-set runs of 9.5–12 h scoring 20–36 (arc3.huikang.dev snapshot 2026-10-16), the mode is 31 and ~4 % score ≤ 27;
the NVARC+ author's five reruns of the identical NVARC notebook scored 29.7 / 31.8 / 26.9 / 32.2 / 31.4.

## Leaderboard state (2026-10-18 01:00 UTC, 3,005 teams)
Gold line (rank 15) 58.06 · silver (147) 32.64 · bronze (295) 31.81 · rank 1000 30.14 · ours rank 1849 (26.39).
~1,500 teams sit in 29–33 = NVARC copies, so ranks inside that band are mostly noise and will reshuffle on private.
Public "NVARC+" notebooks (luxluxshan/arc2-nvarc-v1, dalezhong/arc-agi2-nvarc-plus-ckpt, mayankraaz/…-35-9-lb) all use
the same sorokin 4B checkpoint; NVARC+ v2 = two independent half-cost TTT passes (64 seqs, 8 views) pooled for voting.

## Decision review 2026-10-18 (CPU only, 0 GPU-hours)

**Account / rules (Kaggle API, read-only):** GPU quota 30 h/week, 0 h used, window resets 2026-10-24 00:00;
L4×4 burns quota at 2× (harvest 5.2 h wall = 10.4 h). Max 1 submission/day (1 used in total). Deadlines: entry/merger
Oct 26 23:59, final Nov 2 23:59 UTC. Up to 2 final submissions (wording verified on the sister ARC-AGI-3 rules page;
the ARC-AGI-2 Rules tab needs a browser); Kaggle auto-selects if none chosen. Hidden-set reruns reportedly do not use
quota (forum + one first-hand report; consistent with 0 h used), the commit run does.

**Held-out tasks:** none usable. The checkpoint was pretrained on 609 ARC-AGI-2 training puzzles + 400 RE-ARC
(= ~all 1000 training tasks, 256 augmentations each) plus synthetic puzzles from training and all 120 eval descriptions
(NVARC paper Table 1). ARC-AGI-1 eval: 376/400 tasks are inside ARC-AGI-2 training, 6 in eval; only 18 public tasks
are outside both. NVARC TTT needs ~20 GB per worker (local RTX 3050 has 6 GB).

**Free substitute for the harvest run:** public notebooks already saved full NVARC candidate dumps on all 120 eval
tasks: defiaudit/arc-agi2-lb33-89-minimal-perfpatch (v38, same algorithm, 1,869 view files) and
immu4989/arc26-adaptation-integrity-paper (1,857 files; unsloth 2026.7.1). `tools/rerank_candidates.py` (restricted
unpickler) reproduces both runs' own logged scores exactly (29.86 % and 28.33 %), and dragoctlin's 40-task export (11.33).

| Run (eval) | kgmon outputs | official | oracle (correct anywhere) | no candidate | 1 candidate (correct) |
|---|---|---|---|---|---|
| defiaudit | 48/172 | 29.86 % | 59 | 12 | 12 (3) |
| immu4989 | 44/172 | 28.33 % | 51 | 16 | 9 (2) |
| rokaiya (log) | 45/172 | 27.36 % | 55 | — | — |

**Pre-registered rules on the two full pools: all REJECTED.** Net vs kgmon (wins/losses): R1(β=1) −2 (0/2), R1(β=3) −1
(2/3), R2a −2 (0/2), R2b +1 (1/0), R3(α=0.5) −1 (1/2), R3(α=2) 0, R6 probmul_3 +1 (1/0), R4 0 (upper bound 0 already
from submission.json), R5 −2 (0/2). R6 over all four runs incl. rokaiya (+2/−0) and dragoctlin (0/0): +3/−0 —
weak (sign test p = 0.125), below the bar; NVARC authors chose kgmon with post-deadline LB submissions. Keep kgmon.

**NVARC+ / pooling (simulated from per-view files, eval):** 8 views of one adapter 26.9–27.9 % (halving decode costs
~1–2 pts); 8+8 views from two independent adapters (equal decode budget) 27.5–27.8 % with merged votes and 28.3–28.6 %
with NVARC+'s attempt rule — not better than one 16-view run (28.3–29.9 %), and optimistic (each half used a full-TTT
adapter). Two full runs pooled (2× compute) 28.6 %: oracle rises 59 → 64 but kgmon cannot convert it. NVARC+ author's
LB best after 11 submissions: 32.22. → NVARC+ rejected. Run-to-run on eval: 27.36 / 29.86 / 28.33 %; defiaudit vs
immu4989 solve 41 outputs in common, 7 and 3 alone; union of 3 runs 52 outputs (32.36 %), not reachable by voting.

**Public approaches (2026-10-18):** no public notebook demonstrates more than the NVARC band (~30–34). Big-LLM public
notebooks: Delong Yang (Qwen3.8-27B / Qwen3.6-35B-A3B vLLM) team best 3.33; madarshbb Qwen3.8 agent 15.69 (team
31.39 via NVARC); russcore Qwen3.8 freeform team 32.36. DeepSeek V4 Flash (MIT, 284B/13B active, ARC-AGI-2
semi-private 61.4/56.0/46.0 % max/high/low, verified by ARC Prize): ~167 GB; only public 4×L4 attempt (hisiterbk/dsv4-tp4,
expert offload to 188 GB host RAM) loads in 8.8 min but decodes ~20 tok/s and prefills ~80 tok/s; the 1-bit IQ1_S
mirror is 84.2 GB (no KV headroom in 92 GB) and needs a non-public loader → infeasible here. Teams at 36–88 (e.g.
mikelou1 28.6 → 45.1 since Oct 10) have not published methods.

**Runtime tail (NVARC-family teams, 7,314 submissions on arc3.huikang.dev):** median 10 h 52 m, p75 11 h 17 m,
p90 11 h 57 m; ~12 % end ≥ 11 h 55 m (internal deadline 11 h 50 m); record scores of those runs median 29.4 vs 31.0.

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

**Exact formulas, fixed 2026-10-18 BEFORE loading any candidate file** (data source: public candidate dumps of two
complete NVARC eval runs, defiaudit v38 and immu4989, instead of our own harvest run). Notation for one output's
candidate grid g: n = number of (view, beam) occurrences of g; a = its 8 augmentation NLLs; b = its best beam NLL.
- kgmon (reference) = n − mean(a).  R6 probmul_3 = Σ(3 − beam NLLs) + Σ(3 − a).
- R1(β) = n − mean(a) − β·b, β ∈ {1, 3}.
- R2a = n − median(a); R2b = n − mean(a without its 2 largest values).
- R3(α) = n − α·mean(a), α ∈ {0.5, 2}.
- R4 = kgmon after dropping candidates whose colours ⊄ (test-input colours ∪ train-output colours), unless that drops all.
- R5 = kgmon attempt_1; attempt_2 = best remaining candidate that differs from attempt_1 in shape or in > 2 cells.
- Pool (two full runs merged) = (n_A + n_B) − mean over runs that found g of mean(a); compared with each run alone.
Acceptance (adapted to two pools, fixed now): paired output counts vs kgmon summed over both pools must give
net ≥ +3, ≤ 2 losses, net > 0 in both folds, and net ≥ 0 in each pool. Official metric (per-task mean) reported alongside.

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

## E2b results (2026-10-18; `notes/e2b_qwen_budget_curve.md`, `tools/analyze_e2b.py`) — NO-GO, closed
- Qwen3.8-27B xhigh, one sample per output, answer forced at 8k–48k thinking tokens, on 32 pre-registered eval tasks.
  Wave 1 `abijit111/e2b-qwen-canary` (18 qwen_only outputs, 2.11 quota-h); Wave 2 `abijit111/e2b-qwen-budget-curve`
  (33 outputs, `--max-num-seqs` 30, 4.84 quota-h). Artifacts in `reference/e2b-wave1/`, `reference/e2b-wave2/`.
- Outputs correct at 48k: qwen_only 0.61, both 0.50, nvarc_only 0.40, neither 0.08; qwen_only tasks reproduced
  0 / 1 / 1 / 3 / 5 of 12 at 8k–48k. Tasks Qwen fails run to the 53k cap (48.3k decode tokens per "neither" output).
- Throughput is KV-bound: 905 blocks × 1,600 tokens, 12 Mamba blocks per request → ≤ ~18 long requests. Wave 1
  (≤ 18 running) 321 tok/s; Wave 2 at 30 running thrashed (80 preemptions, 161 tok/s, 3 outputs timed out).
- Pre-registered verdict **NO-GO** (time fit). Best case, not pre-registered (Wave 1 speed): 48k / gate < 0.15 / NVARC
  at half runtime (unmeasured cut) +3.8 / +3.3 pts with a ~2 % time margin — not robust for 240 hidden tasks.
  Owner, 2026-10-19: Qwen not integrated; final architecture = NVARC alone (guarded by
  `tests/test_submission_isolation.py`).

## E3 results (2026-10-19; `notes/e3_nvarc_repair_probe.md`, `tools/analyze_e3.py`) — NO-GO, closed
- Model-probability near-miss repair, `abijit111/e3-repair-probe` v1 (NVARC's TTT unchanged on 26 eval tasks: 13 outputs
  1–3 cells off in the public runs, 13 controls), 1,694 s, ~0.97 quota-h, 26 / 26 measured. Artifacts `reference/e3/`.
- (1) localised 6 / 13, (2) truth preferred 3 / 13, (3) **recovered 0 / 13**, (4) **controls changed 0 / 13**,
  (5) submission cost 23.5 s → NO-GO.
- Why: for 10 / 13 near-misses NVARC's own TTT model gives the near-miss a higher likelihood than the truth (+0.8 to
  +18.4 nats) — the errors are the model's beliefs; for the other 3 the wrong cells only improve jointly (each single
  fix +6 to +12 nats), so greedy repair cannot reach them. The repair ceiling (+6.1 / +7.8 pts) is not reachable.

## Early-stop submission notebook (2026-10-19; `tools/make_nvarc_early_stop.py`, `tests/test_nvarc_early_stop.py`)
- Kaggle smoke test (commit run, 2026-10-20, 4 debug tasks): early stop on 981571dc (share 1.0) and aa4ec2a5 (0.5),
  8 views each, both still correct; the other two decoded all views; submission.json 0 format problems; 3/4 tasks.
- `kernels/nvarc-2026-early-stop/` (`abijit111/nvarc-2026-early-stop` v1, pushed 2026-10-20) = the submission notebook with one
  change in `arc_solver.py`: after every output's 8 untransposed views, if every output's kgmon-best grid holds ≥ 50 % of
  its (view, beam) votes, the task's 8 transposed views are skipped; if the check fails, the task decodes everything.
- Evidence: on the two public eval runs the notebook's own rule stops 27 / 24 tasks, loses 0 solved outputs (gains 1 in
  immu4989) and saves 1.25 / 1.03 GPU-h ≈ 0.57 h of a 240-task hidden run (`analysis/2026-10-19/nvarc_levers.py`).
- Purpose: execution safety (≈ 12 % of NVARC-family hidden runs reach NVARC's 11 h 50 m stop and score lower), not score.

## Rejected hypotheses
- NVARC near-miss repair driven by the model's own probabilities — E3 NO-GO 2026-10-19 (0 / 13 recovered).
- NVARC + Qwen3.8-27B hybrid on Kaggle 4×L4 — E2b NO-GO 2026-10-18 (time fit; KV-bound throughput).
- Hidden-run time starvation — rejected (simulation: all 240 tasks start, ~1.2 h spare).
- Stability-based re-ranking (public notebook by dragoctlin) — measured −1 to −2 outputs vs kgmon.
- TRM ensemble with 4B model — NVARC paper: 27.22 → 27.22 (no gain).
