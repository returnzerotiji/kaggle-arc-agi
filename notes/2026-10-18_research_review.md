# Research review — 2026-10-18 (CPU only; no GPU quota spent, nothing committed or submitted)

Evidence labels: **[MEASURED]** by us in this repository · **[OFFICIAL]** read today from the Kaggle API
(competition pages / account endpoints) · **[PUBLISHED]** paper or ARC Prize page · **[REPORTED]** by another
participant (forum / notebook), unverified · **[HYPOTHESIS]** ours, untested.
Scripts and their outputs: `analysis/2026-10-18/` (see its README).

## 1. Reference repository `returnzerotiji/kaggle-arc-agi`
Empty **[MEASURED]**: GitHub API — commits "Git Repository is empty" (409), contents "This repository is empty",
no branches; `git ls-remote` returns no refs; web page shows "This repository is empty". Created
2026-10-18 01:32 UTC, public, no licence. Nothing to inspect or reuse. It is **public**: pushing competition code there
would trigger the rules' public-sharing obligation (§2).

## 2. Rules and operational constraints
Official ARC-AGI-2 rules **[OFFICIAL]** (`kaggle competitions pages` API, page "rules", 37,931 chars):
- "You may submit a maximum of one (1) Submission per day." "You may select up to two (2) Final Submissions for
  judging." A Final Submission is "selected by the user, or automatically selected by Kaggle in the event not selected
  by the user". "The Private Leaderboard determines the final standing." *Not stated:* that the better of the two counts
  (Kaggle convention, unverified for this competition).
- Code requirements: notebooks only; CPU/GPU ≤ 12 h; no internet; "External data, freely & publicly available, is
  allowed, including pre-trained models"; output `submission.json`; runtimes obfuscated (up to 10 min variance).
- L4×4: "consume GPU quota at twice the rate … We may increase this rate"; L4 only for this competition's notebooks.
- Winner licence: CC-BY 4.0 for the submission and its source code; "open source system, open source model, and open
  source weights/parameters" per the OSI Open Source AI checklist; carve-out for pretrained models/data with
  incompatible licences (the two clauses conflict; forum thread 740268 unanswered).
- Code sharing: no private sharing outside the team; public sharing is allowed only if also shared on Kaggle
  (forum/notebooks), and is deemed OSI-licensed. Open-source code used must be OSI-licensed.
- Evaluation text reads per-output, but all 223 distinct public-LB scores fit only a per-task average over 120 tasks
  **[MEASURED]** (see `tools/score_submission.py`).
Account **[OFFICIAL]**: GPU quota 30 h/week, 0 h used, window resets 2026-10-24 00:00; 1 submission/day, 1 used.
Kaggle staff statements in the forum (thread 747515, 750234) **[REPORTED, by Kaggle staff]**: hidden-run queue delay
~33 h (Oct 10) → ~14 h (Oct 13) → ~3–5 h (Oct 16); at most one pending submission per team; "a submission every other
day per team is about what we have capacity for"; 2× quota accounting for L4×4 enforced; dataset download time is not
counted in runtime. Commit runs on L4×4 have queued 7–17 h at peaks (thread 743927, participants).
Hardware: 4 × L4 23,034 MiB **[MEASURED in E1]**; 188 GB RAM, `nproc` 46, driver 580 — from another participant's
4×L4 session log (hisiterbk/dsv4-tp4, Sep 11) **[REPORTED]**, to be measured in our next session. Local machine:
Ryzen 7 7445HS 12 threads, 15.2 GB RAM, RTX 3050 6 GB **[MEASURED]**.

## 3. What limits NVARC (two complete public eval candidate dumps + rokaiya submission) [MEASURED]
- Selection is exhausted: every pre-registered rule rejected (EXPERIMENTS.md); pooling two runs does not help.
- Generation is the bottleneck: per run 101–105/172 outputs have candidates but never the answer; 12–16 have none.
- Near-misses per run: 13–14 outputs ≤3 cells off (5–8 are kgmon top-1); 23–27 more within 4–10 cells. They are
  rule-level errors (a mis-period in 1ae2feb7, one column wrong in 16de56c4, a 4×2 block in 0934a4d8), not noise.
- Complementarity with Qwen3.8-27B xhigh (ARC Prize per-task table **[PUBLISHED]**): task-level phi = 0.07;
  both 12, NVARC-only 19, Qwen-only 28, neither 61 → union 59/120 vs 31 (NVARC) / 40 (Qwen).

## 4. Directions re-evaluated
**D1 — route small-output tasks to Qwen3.8 (as proposed): DEMOTED.** The ≤100-cell threshold was chosen after looking
at eval (in-sample +3.9 pts was selection bias). 2-fold cross-validation over a fixed threshold grid: out-of-fold gain
+0.6 / +1.7 / +1.0 pts for the three NVARC runs, even assuming ARC Prize pass@2 accuracy **[MEASURED]**. Size is a weak
router; the complementarity is real but not size-shaped.

**D2 — near-miss repair: DEMOTED to a GPU-only probe.** Cross-candidate agreement does localise wrong cells (AUC 0.89 /
0.80), but 23/138 and 46/144 wrong cells have full agreement (every candidate makes the same mistake). Per-cell
consensus: 0 new solves, −2/−1 when used as attempt_2. Symmetry repair: 0. Train-output symmetry invariants detect
0/25 and 0/27 near-misses — transductive answers cannot be verified against the training pairs **[MEASURED]**.
Only a model-probability search (enumerate alternatives at low-confidence cells, re-score with the 8-view NLL) remains
untested; ARChitects 2025 [PUBLISHED] built refinement into a diffusion model and still scored below NVARC.

**D3 — CPU program search (icecuber): ABANDON.** Implementation: C++17,
~7,200 lines, MIT, no network calls **[MEASURED]**. Built locally with MSYS2 g++ 16.2 after two scratch patches (static
link with `-lstdc++exp`; Windows path regex). Depth 2 on all 172 eval outputs: 42 s wall with 6 workers, per output
median 0.8 s, max 24.3 s, peak memory ≤ 89 MB; **1/172 correct (981571dc_0), also solved by NVARC in all 3 runs →
0 unique** **[MEASURED]**. Depth 3: 871 s wall (6 workers; 5,131 CPU-s), per output median 21.5 s, p90 52 s,
max 296 s, peak memory median 215 MB, max 2.68 GB; **3/172 correct (981571dc_0, aa4ec2a5_0, f931b4a8_1); 1 not solved
by any NVARC run (f931b4a8_1), and 0 new solves when icecuber only fills attempt slots NVARC leaves empty (17 / 19
such outputs)** — using it would mean displacing NVARC's attempt_2, a rule that could only be tuned on 1 example
**[MEASURED]**. External evidence: ARC-AGI-2 paper 1.6 % (semi-private) [PUBLISHED]; a public "verified search" DSL
0/120 eval; symbolic-only teams 0.00–0.83 on the hidden LB [REPORTED/LB].

**D4 (new, top) — a reasoning-model solver as a first-class component, combined with NVARC per task.**
- Evidence for: Qwen3.8-27B (Apache-2.0) 42.4 % xhigh / 22.8 % low on ARC Prize's semi-private set [PUBLISHED];
  near-independence from NVARC (phi 0.07) [MEASURED]; teams that report Qwen3.8 pipelines hold verified LB team scores
  of 45.14 (mikelou1: "not a NVARC ensemble", CV ~60 % claimed), 45.14 (Anil Thomas), 32.78 (NguyenThanhNhan: FP8 +
  MTP, xhigh, forced stop at 49k tokens), with naive all-task runs at 15–27 [REPORTED]; our E1 already installs and
  serves the model offline on 4×L4 (10.7 min setup, 362–460 tok/s at 16 concurrent) [MEASURED].
- Evidence against: at affordable budgets Qwen's single-sample accuracy is probably close to NVARC's, so *replacing*
  NVARC on a subset gains little — the value of phi ≈ 0 appears only when both answer the same task (one attempt each),
  which needs both inside 12 h; E1 reproduced 3/8 ARC-Prize low-effort solves at pass@1; xhigh needs ~64–87k tokens
  per attempt [REPORTED/PUBLISHED]; a second software stack (vLLM 0.19, py3.12) next to NVARC's (unsloth, py3.11 image)
  is unproven together — NVARC on a py3.12/unsloth-2026 stack is shown only by immu4989 with a non-public wheel set.
- Weakest assumption: our serving reproduces enough of ARC Prize's accuracy at a token budget that leaves room for
  NVARC (or replaces it outright).

**D5 — fine-tune the NVARC 4B model further (e.g. on the 120 public eval tasks): SPECULATIVE.** One team reports its
best score (37.22 LB) came from an NVARC fine-tune [REPORTED]; another found no gain from 342k synthetic tasks
(thread 748895) [REPORTED]. Costs quota, and evaluation would consume the only local validation set.

Rejected earlier, still rejected: ranking rules, NVARC+ two-seed pooling, DeepSeek V4 Flash on 4×L4 (20 tok/s offload;
84 GB 1-bit), ARChitects diffusion (weaker; trained on eval), TRM ensemble, BARC induction (0.8 % ARC-AGI-2 eval).

## 5. Ranked experiments (none launched)
| ID | Hypothesis (one each) | Baseline | Data / contamination | Pass → next | Wall / quota |
|---|---|---|---|---|---|
| **E2b** | Our Qwen3.8 serving, xhigh, 1 sample per output, reproduces ARC Prize solves at a budget that fits a hybrid | ARC Prize per-task xhigh pass@2; NVARC 3 runs | 32 eval tasks / 51 outputs pre-registered in `analysis/2026-10-18/e2b_design.json`, stratified by (ARC Prize solved) × (NVARC solved); Qwen may have seen public eval (ARC Prize eval 33 % < semi-private 42 % argues against), NVARC inflated on eval | see criteria below | ≤ 2.5 h / ≤ 5.0 quota-h |
| E5 | NVARC (py3.12 unsloth stack) and the vLLM server run in one 4×L4 session in sequence without OOM or version conflicts | E1 + baseline separately | 4 debug tasks | integration time ≤ 25 min, both phases succeed | ~0.7 h / ~1.4 |
| E3 | The wrong cells of near-miss candidates rank among the least-confident cells under the task's TTT model, and the 8-view NLL prefers the true grid | none (mechanism probe) | ~12 eval near-miss outputs from the dumps; NVARC contaminated | ≥ 50 % of ≤3-cell near-misses localised in the 8 least-confident cells AND truth preferred in ≥ 70 % → build repair | ~0.7 h / ~1.4 |
| E4 | icecuber depth 3 adds ≥ 2 eval outputs NVARC never solves | NVARC 3 runs | eval (clean for icecuber) | **done: 1 unique, 0 via empty slots → FAIL, abandon D3** | 14.5 min local CPU |

E2b criteria (fixed before running): measure per stratum the pass@1 solve rate at forced-answer budgets of 16k / 32k /
48k / 64k thinking tokens (answers forced from the same traces), tokens per output, aggregate tok/s, failures.
GO for a hybrid build if (a) ≥ 5 of the 12 "Qwen-only" tasks are solved at some budget b, (b) the planner projection
— NVARC at reduced cost plus Qwen at b on every hidden task, one attempt each — fits in ≤ 10.5 h at the measured
throughput, and (c) ≤ 2 of 51 requests fail or are unparseable. GO for a Qwen-primary build instead if the projected
all-task Qwen score at a fitting budget exceeds NVARC's same-sample score by ≥ 3 tasks of 32. Otherwise NO-GO for D4
(record and fall back to NVARC-family submissions). Low power: 12 tasks per key stratum detect only large effects.

## 6. Experiment ledger (draft; to become `LEDGER.md` after approval)
| ID | Code version | Config | Data | Result | Runtime / quota | Decision | Next |
|---|---|---|---|---|---|---|---|
| B-v2 | 9fdd31e | NVARC unchanged + data path + model resolver | hidden | public 26.39 | ~11 h (hidden; no quota) | keep as fallback | — |
| E1 | 3f18512 | Qwen3.8-27B FP8, vLLM 0.19, MTP2, 16 conc. | 16 eval tasks | 362–460 tok/s; low 5/20 outputs | 53 min / ~1.76 | NO-GO for the planned ensemble | E2b |
| R1–R6 | uncommitted `tools/rerank_candidates.py` | pre-registered rules | 2 public eval dumps | all rejected (best +1) | CPU | keep kgmon | — |
| NV+ | scratch `view_budget.py` | two-adapter pooling | 2 public eval dumps | no gain | CPU | reject NVARC+ | — |
| D1-cv | scratch `d1_checks.py` | size routing, 2-fold CV | eval + ARC Prize table | +0.6 to +1.7 pts out-of-fold | CPU | demote D1 | E2b |
| D2-cpu | scratch `d2_analysis.py` | agreement, consensus, symmetry | 2 public eval dumps | AUC 0.89/0.80; repairs 0 or negative | CPU | demote D2 | E3 (optional) |
| D3-d2 | icecuber + 2 scratch patches | depth 2, 6 workers | eval 172 outputs | 1/172, 0 unique; 42 s | local CPU | — | depth 3 |
| D3-d3 (E4) | same | depth 3, 6 workers, 300 s cap | eval 172 outputs | 3/172, 1 unique, 0 via empty slots; max 2.68 GB | 14.5 min local CPU | abandon D3 | — |
