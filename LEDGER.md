# Engineering ledger

Chronological log of what was done, when, with which code, and what it cost. Times are UTC. "Commit" is the commit
that contains the work; work recorded in a later commit than it was done says so. Experiment details and outcomes
are in `EXPERIMENTS.md`; research notes are in `notes/`.

## 2026-10-16 — session 1 (Claude Code; the chat transcript was later lost, the repository was not)

| Time | Event | Commit | GPU quota |
|---|---|---|---|
| before 11:44 | Phase-1 research: competition facts, data facts, prior results, hypotheses H1–H4, plan (`notes/phase1_research.md`). Built the NVARC 2026 baseline from Sorokin's notebook (`tools/make_nvarc_2026_baseline.py`), verified identical to the "Failed in AIMO" V1 code that scored 33.89 publicly. Log-analysis, scoring and simulation tools; harvest-notebook builder and verifier; E1 kernel. | `d5a48e3` 11:44 | — |
| 11:44–11:51 (exact time not recorded) | Baseline v1 failed on Kaggle after ~4 min: Kaggle had moved model mounts to `/kaggle/input/models/…`. | — | small |
| 11:51 | Baseline v2: model-directory resolver; algorithm unchanged. Commit run on 4 debug tasks (2.5/4 solved, valid `submission.json`). | `9fdd31e` | ~0.8 h (est.) |
| 11:53 | E1 kernel switched to the install/serve recipe proven on Kaggle 4×L4; hash-verified extra wheels; global deadline. | `3f18512` | — |
| 12:19 | **First submission**: baseline v2 (ref 57268782). | — | none (scoring runs reportedly not billed) |
| 12:20–13:11 | E1: Qwen3.8-27B FP8 on 4×L4 — 362–460 tok/s, low effort 5/20 outputs, pre-registered rule → **NO-GO** for the planned NVARC+Qwen ensemble. | results `08cd6bc` 14:32 | ~1.76 h |

## 2026-10-18 — session 2 (previous chat lost; context rebuilt from the repository and the Kaggle API)

| Time (approx.) | Event | Commit | GPU quota |
|---|---|---|---|
| 01:00 | Observed that the submission had scored **26.39** public (rank 1849/3005; exact scoring time unknown). Leaderboard and rerun-noise analysis: within the NVARC-family spread (one participant's 5 identical reruns: 26.9–32.2). | checkpoint C1 (pending approval) | 0 |
| 01:00–02:00 | Official metric corrected: public scores fit only a per-task average over 120 tasks. `tools/score_submission.py` now reports it (27.36 % for the rokaiya eval run, not 26.16 %). | C2 (pending) | 0 |
| 01:00–02:00 | Found two complete public NVARC candidate dumps of the evaluation set; fixed the exact reranking formulas **before** loading them; R1–R6 all rejected (best +1 output); NVARC+ two-seed pooling rejected in simulation. `tools/rerank_candidates.py`. | C4 (pending) | 0 |
| 02:00–03:00 | Research review: official rules and forum read via the Kaggle API; D1 size routing demoted (2-fold CV +0.6..+1.7 pts), D2 cheap repairs fail, D3 icecuber abandoned after local depth-2/3 runs, D4 NVARC+reasoning-model hybrid proposed, E2b pre-registered. A parser bug in the scratch scripts was found and fixed; results unchanged. | C5 (pending) | 0 |
| 03:16 | GitHub repository `returnzerotiji/kaggle-arc-agi` confirmed **empty and public**. Recovery point created outside the repository and verified (bundle: complete history, 4 commits; archive: 322 files byte-identical). Repository documentation drafted. | C7 (pending) | 0 |
| ~03:45 | Rehearsing the checkpoint in a throwaway clone showed that a fresh clone (no `data/`, which may not be redistributed) fails 4 scorer tests with `FileNotFoundError`; they now skip with a pointer to the download step. | C6 (pending) | 0 |
| ~04:00–06:00 | GitHub work stopped by the owner: the public repository stays empty; history is kept locally until sharing is allowed (after 2026-11-02 23:59 UTC). | — | 0 |
| ~04:00–06:00 | Review of the uncommitted work: the per-task metric agrees with NVARC's own logged "Reload score" in all four runs (32.83, 11.33, 35.83, 34.0 → /120 = our 27.36, 9.44, 29.86, 28.33 %); the restricted unpickler blocks a code-execution pickle (new test); kgmon / probmul_3 equal NVARC's own functions (new test); licences re-checked at source (Qwen3.8-27B-FP8 apache-2.0 at 017b9c7; Kaggle models Apache 2.0; vLLM wheelhouse dataset licence "other", overlay "unknown"). | pending | 0 |
| ~04:00–06:00 | E2b implemented locally (new kernel, analysis tool, mock server, tests); budget grid amended before any run on cost grounds (`notes/e2b_qwen_budget_curve.md`); NVARC per-task outcomes derived (`analysis/2026-10-18/nvarc_eval_outcomes.json`). 22 tests pass. **Not run on Kaggle.** | pending | 0 |
| ~06:30–07:30 | E2b paused by the owner for a technical audit (CPU only). Findings: E1's "3 of 8" was mostly missing answers (13 of 20 low-effort outputs ended `stop` with empty `content`; vLLM 0.19's Qwen3 parser files a reply without `</think>` as reasoning); the v1 GO rule ignored what Qwen's attempt_2 displaces (exact ceiling of the realizable rule 48.2–48.6 % vs oracle 49.3–50.7 %, NVARC 27.4–29.9 %); prefix caching runs in vLLM's experimental Mamba "align" mode; quota ≤ ~5.2 h, not 5.0; the prompt equals ARC Prize's public harness template except one newline. | pending | 0 |
| ~07:30–08:40 | E2b plan v2 implemented locally (amendment 2 in `notes/e2b_qwen_budget_curve.md`): Wave-1 canary kernel `kernels/e2b-qwen-canary/` (generated by `tools/make_e2b_canary.py`) with FP8-vs-BF16 KV and MTP checks; kernel changes K1–K13 (echo-aware parser, tail retries, per-budget errors, failure classes, capacity capture …); `tools/analyze_e2b.py` rewritten (exact 2-attempt rules incl. gate and agreement, gate-aware time fit, 120-task model estimate, `--plan`); `analysis/2026-10-18/nvarc_per_output.py` → `nvarc_eval_per_output.json`. A design flaw caught in review before any run: `prompt_logprobs` could exhaust GPU memory on L4, replaced by one-position probes. 37 tests pass. **Not run on Kaggle.** | pending | 0 |
| ~08:45–12:20 | Plan v3 (owner's decisions), implemented locally: prompt byte-identical to ARC Prize's public harness (E1's text was one newline short); forced answers stop on the probed end-of-sequence ids (248046, 248044) with a 3,072-token cap; `--max-model-len` 65,536 for Wave 1 and 81,920 for Wave 2; per-request cached tokens via `--enable-prompt-tokens-details`; gates 0.15 / 0.2 added; lean Wave 1 = startup + 1-minute probes + the 18 qwen_only outputs in one batch, ≤ 70 min, extras off. Exact token counts with the hash-verified Qwen3.8 tokenizer (reconstruction = vLLM's prompt_tokens on 21/21 E1 requests): longest prompt 22,007 (all) / 7,607 (Wave 1), largest answer 2,700. 43 tests pass. **Not run on Kaggle.** | pending | 0 |
| ~12:30–13:10 | Owner greenlit Wave 1. Before the push: MTP self-check switched on; in-run abort rules added (stall, leak, cap failure) because the Kaggle API cannot cancel a session without its id (live logs are available: `kaggle kernels logs --follow`). 45 tests pass. **Push blocked: Kaggle rejects the cached OAuth login (401 on every call) — the owner must run `kaggle auth login`.** | pending | 0 |
| 13:30–14:35 | Owner re-authenticated (the `KGAT_` token in `~/.kaggle/kaggle.json` works only when passed as `KAGGLE_API_TOKEN`). **Wave 1 run** `abijit111/e2b-qwen-canary`: pushed 13:30:57, complete by 14:35; script 3,789 s, no abort, 0 errors, 0 preemptions, peak KV 49.8 %, 321 tok/s aggregate (20 tok/s per request). qwen_only tasks fully solved 0 / 1 / 1 / 3 / 5 of 12 at 8k / 16k / 24k / 32k / 48k (natural 4); 0 empty-content stops; MTP check not run (time gate: 111 s left < 2 min). `tools/analyze_e2b.py`: PARTIAL (only qwen_only measured). Artifacts in `reference/e2b-wave1/`. | pending | **2.11 h** (API: 7,593 s) |
| 15:32 → | **Wave 2 pushed** (owner's GO): `abijit111/e2b-qwen-budget-curve` v1, full mode, the 33 outputs Wave 1 did not measure (both 8, nvarc_only 10, neither 15). Changes from Wave 1's code, 2 lines: `--max-num-seqs` / client pool 30 (was 20, owner) and the skip list of Wave 1's 18 outputs; cap 150 min (owner chose it over 110 after a KV/time simulation: 30 requests at Wave-2 lengths need 101–118 % of the KV pool, so preemptions are expected, and the session could need 89–125 min). Kernel sha256 `2d1b4b86…`; Wave-1 source saved in `reference/e2b-wave1/kernel_as_pushed/` (identical to Kaggle's copy). 46 tests pass. The owner's command named the canary path, which would have rerun Wave 1 (canary mode ignores the skip list). **Result** (session ~145 min, ended ~17:58 at the stop-new-work point; local machine asleep 15:58–04:26, outputs pulled 2026-10-19 04:32): KV 100 %, **80 preemptions** (first at 2,808 s with 30 running), throughput 161 tok/s median (Wave 1: 321), 11.9 tok/s per request; 18 of 30 finished traces hit the 53,248 cap; 3 "neither" outputs cut at the deadline; 5 forced answers hit the 3,072 cap (large grids). Merged `tools/analyze_e2b.py`: **NO-GO** (pre-registered; Wave-2 throughput and 3 infra-classed timeouts). Sensitivity at Wave 1's 321 tok/s: only 48k / gate < 0.15 / NVARC half-runtime cut (unmeasured) passes, +3.8 / +3.3 pts, with a ~2 % time margin after weighting by the routed strata. Artifacts in `reference/e2b-wave2/`. | pending | **4.84 h** (API: 17,417 s) |


## 2026-10-19 — session 3 (continued)

| Time (approx.) | Event | Commit | GPU quota |
|---|---|---|---|
| ~04:30–05:00 | Owner accepted E2b's NO-GO: final architecture = NVARC alone. E2b closed out in `notes/e2b_qwen_budget_curve.md` (Results) and `EXPERIMENTS.md`; new `tests/test_submission_isolation.py` fails if the submission notebook references or attaches anything Qwen3.8/vLLM (it does not today; 47 tests pass). | pending | 0 |
| ~05:00–06:00 | NVARC lever analysis (CPU, `analysis/2026-10-19/`, two public eval runs): TTT 32 %, decode+score 67 % of GPU time; tasks with vote share < 0.25 take ~60 % of it for ~8 % solves; early stop at 8-view share ≥ 0.5 loses 0 solves and saves ≈ 0.57 h of a hidden run; lower per-task caps lose solves; 12 / 16 outputs have no candidate (model, not time); near-miss repair ceiling +6.1 / +7.8 pts. E3 (model-probability repair probe) drafted in `notes/e3_nvarc_repair_probe.md`, awaiting approval. | pending | 0 |
| 05:22 | **Submission 57383675** (owner's GO): `abijit111/nvarc-baseline-2026` v2 resubmitted unchanged (Kaggle's code verified identical to commit 9fdd31e) — independent draw 2 for the two-final-submission strategy. | — | none (hidden rerun) |
| ~05:25–07:30 | Owner approved E3's GO rules. E3 implemented locally: `kernels/e3-repair-probe/` (NVARC's notebook pattern; NVARC sources byte-identical; probe `e3_repair_probe.py`), `tools/make_e3_notebook.py`, `tools/analyze_e3.py`, `tests/test_e3_probe.py` + `tests/mock_nvarc_backend.py`; targets in `analysis/2026-10-19/e3_targets.json` (near-misses as cell diffs). Planted mapping bugs are caught. **Not pushed** (needs the owner's approval). | pending | 0 |
| ~12:00–12:50 | Pre-run forecast from NVARC's logged scoring times showed criterion (5) as first measured would fail whenever repair works; owner chose option B: (5) judged on the submission cost (start pass excluded, near-misses at 10/172). Added in-run safeguards (a worker stops waiting when the previous one failed to start; a worker stops after 2 consecutive task failures); fixed a flaky timing assertion (single end timestamp). 16 E3 tests, 63 in total, pass. | pending | 0 |
| 12:51 → ~13:20 | **E3 pushed** (owner's GO): `abijit111/e3-repair-probe` v1 (probe sha256 `7cd53608…`, notebook `b302c313…`); 26 eval tasks (13 near-miss, 13 control), 4×L4, 75-min cap. **Result: NO-GO** — session 1,694 s, 26 / 26 measured, no errors; localised 6/13, truth preferred 3/13, recovered **0/13**, controls changed **0/13**, submission cost 23.5 s. NVARC's own model prefers 10 of 13 near-misses over the truth. Artifacts `reference/e3/`. (Local note: the Kaggle CLI log stream crashes on unsloth's emoji under cp1252 — run it with `PYTHONIOENCODING=utf-8`.) | pending | **0.97 h** (API: 3,481 s) |

| ~13:30–15:00 | Owner: internal NVARC upgrades abandoned; variance farming + execution safety. **Early-stop submission notebook** built locally: `kernels/nvarc-2026-early-stop/` (`abijit111/nvarc-2026-early-stop`) by `tools/make_nvarc_early_stop.py` — the submission notebook with 3 additions in `arc_solver.py` only. `tests/test_nvarc_early_stop.py`: 4-task mock run of NVARC's real worker loop and final cell (stubbed torch/unsloth, scripted DFS) — stops exactly at ≥ 0.5 on all outputs, skips only transposed views, identical answers elsewhere, Kaggle format valid; a failing check decodes everything; the notebook's rule replayed on both public eval runs: 27 / 24 stops, 0 solves lost. Planted bugs (> for ≥, no vote count, wrong batch) are caught. 69 tests pass. **Not pushed** (owner reviews the diff first). | pending | 0 |


## 2026-10-20

| Time (approx.) | Event | Commit | GPU quota |
|---|---|---|---|
| by 02:45 | Submission 57383675 (unchanged baseline rerun, draw 2) scored **30.97** public (draw 1: 26.39). | — | none |
| 02:45 → ~03:07 | **Early-stop notebook pushed** (owner approved the diff): `abijit111/nvarc-2026-early-stop` v1 (notebook sha256 `56d8c995…`, = generator output). **Commit run (smoke test) passed**, 1,303 s: early stop on 981571dc (8-view share 1.0) and aa4ec2a5 (0.5) — 8 views decoded, 0 transposed; 0934a4d8 and 36a08778 decoded all views; no failed check, no timeout, no traceback. `submission.json`: 120/120 tasks, 0 format problems (`tools/score_submission.py`), 116 placeholder tasks, debug tasks 3/4 solved (981571dc and aa4ec2a5 correct after the early stop), NVARC's "Reload score: 3.0". Output in `reference/nvarc-2026-early-stop-commit/`. Ready for daily submissions. | pending | **0.72 h** (API: 2,609 s) |

| 03:49 | **Submission 57420756** (owner's GO): `abijit111/nvarc-2026-early-stop` v1 — first daily draw of the submission phase. | — | none (hidden rerun) |
| ~03:55 | **Commit `cd5d7c4`** (owner-approved, local only, nothing pushed): the early-stop kernel, its generator and its tests (`kernels/nvarc-2026-early-stop/`, `tools/make_nvarc_early_stop.py`, `tests/test_nvarc_early_stop.py`, `tests/test_submission_isolation.py`); verified in a clean worktree of the commit (6 passed, 1 skipped — the replay needs the public dumps). Other work since 08cd6bc stays uncommitted. | `cd5d7c4` | 0 |
| ~04:00 | **Engineering LOCKED** (owner): daily submission phase — once every 24 h, submit exactly `abijit111/nvarc-2026-early-stop` v1 when the previous submission is no longer pending; select the 2 best public scores before 2026-11-02 23:59 UTC. Protocol in EXPERIMENTS.md (STATUS). | — | 0 |

GPU quota used this week (window 2026-10-17 → 2026-10-24 00:00 UTC, 30 h): **8.64 h** (Kaggle API `time_used` 31,100 s after the early-stop commit run). Daily submissions use no quota (hidden reruns).

## 2026-10-21 — daily submission phase

| Time (UTC) | Event | Commit | GPU quota |
|---|---|---|---|
| by 02:17 | Submission 57420756 (early stop v1, draw 2026-10-20) scored **28.06** public. Public draws so far: 26.39, 30.97 (baseline), 28.06 (early stop). The Kaggle API reports no runtime for hidden runs. | — | none |
| 02:17 | **Submission 57461566**: `abijit111/nvarc-2026-early-stop` v1, "daily draw Oct 21". | — | none (hidden rerun) |

## 2026-10-22 — daily submission phase

| Time (UTC) | Event | Commit | GPU quota |
|---|---|---|---|
| by 11:08 | Submission 57461566 (early stop v1, draw Oct 21) scored **29.31** public. Public draws so far: 26.39, 30.97 (baseline); 28.06, 29.31 (early stop). | — | none |
| 11:09 | **Submission 57522166**: `abijit111/nvarc-2026-early-stop` v1, "daily draw Oct 22". | — | none (hidden rerun) |

## 2026-10-23 — daily submission phase

| Time (UTC) | Event | Commit | GPU quota |
|---|---|---|---|
| by 04:40 | Submission 57522166 (early stop v1, draw Oct 22) scored **30.97** public. Public draws so far: 26.39, 30.97 (baseline); 28.06, 29.31, 30.97 (early stop). | — | none |
| 04:41 | **Submission 57549370**: `abijit111/nvarc-2026-early-stop` v1, "daily draw Oct 23". | — | none (hidden rerun) |

## 2026-10-24 — daily submission phase

| Time (UTC) | Event | Commit | GPU quota |
|---|---|---|---|
| by 01:26 | Submission 57549370 (early stop v1, draw Oct 23) scored **29.31** public. Public draws so far: 26.39, 30.97 (baseline); 28.06, 29.31, 30.97, 29.31 (early stop). | — | none |
| 01:27 | **Submission 57578177**: `abijit111/nvarc-2026-early-stop` v1, "daily draw Oct 24". | — | none (hidden rerun) |
