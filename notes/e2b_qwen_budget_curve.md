# E2b — Qwen3.8-27B accuracy versus thinking budget (run 2026-10-18; verdict NO-GO; closed)

Status 2026-10-19: both waves run (Wave 1 13:31–14:35 UTC, Wave 2 15:32–~17:58 UTC, 2026-10-18); merged pre-registered
verdict **NO-GO**; the owner agreed and Qwen is not part of the submission. Results at the end. (Status before the runs:
plan v3 implemented and tested locally, 43 tests, 2026-10-18 12:20 UTC.)
Pre-registration: `notes/2026-10-18_research_review.md` §5 and `analysis/2026-10-18/e2b_design.json` (seed 20261018),
both written before any E2b code existed. Three amendments since, all before any run (below).

## Why
NVARC (transduction) and Qwen3.8-27B (a reasoning LLM) are nearly independent on the public evaluation set (task-level
phi 0.07: both 12, NVARC-only 19, Qwen-only 28, neither 61). Their union is far above either, but only if both can
answer the same hidden tasks inside 12 h on 4×L4. Our only Qwen measurement on Kaggle (E1) was at low effort; at xhigh
it measured nothing usable. E2b measures the three unknowns that decide whether a hybrid is worth building:
reproduction of ARC Prize's xhigh solves under our serving, accuracy as a function of thinking budget, and tokens/s.

Sizing the prize (exact, per output, all 120 eval tasks; Qwen stand-in = ARC Prize's xhigh table, i.e. a ceiling):
NVARC attempt_1 + Qwen as attempt_2 reaches 48.2–48.6 % against 27.4–29.9 % for NVARC and 49.3–50.7 % for the
(unrealizable) union, so the two-attempt slot collision costs only 0.7–2.5 pts of ceiling. The break-even
reproduction rate is 10–22 % (Qwen everywhere) or 11 % (gate at vote share < 0.25). What decides is the reproduction
rate at an affordable budget, which only E2b can measure.

## Hypothesis (one)
With our E1 serving stack (vLLM 0.19, FP8 weights, FP8 KV cache, MTP-2) on Kaggle 4×L4, Qwen3.8-27B at xhigh with one
sample per test output, its answer forced at a thinking budget b ≤ 48k tokens, solves at least 5 of the 12 "Qwen-only"
tasks (ARC Prize solved them at xhigh pass@2; NVARC did not), at a throughput that lets NVARC (reduced) plus Qwen at b
fit in 10.5 h. Wave 1 first checks that the serving stack does not handicap the model (amendment 2).

## Baselines and data
- ARC Prize's per-task xhigh pass@2 table (by construction: 12/12 in "qwen_only", 6/6 "both", 0/6 "nvarc_only",
  0/8 "neither").
- NVARC, three independent runs: per task `analysis/2026-10-18/nvarc_eval_outcomes.json`; per output with attempts,
  vote shares and full candidate pools `analysis/2026-10-18/nvarc_eval_per_output.json` (attempt_1 alone 24.6–25.0 %,
  both attempts 27.4–29.9 % official metric). On the 32 sampled tasks: attempt_1 31.8–38.0 %, attempt_2 alone
  4.7–10.4 %, both 36.5–45.3 %.
- Data: 32 public evaluation tasks / 51 test outputs: qwen_only 12 tasks / 18 outputs (population 28), both 6 / 8 (12),
  nvarc_only 6 / 10 (19), neither 8 / 15 (61). This was the third draft: two earlier draws were rejected as
  unrepresentative after inspecting their NVARC / ARC Prize composition (no Qwen result existed).
- Contamination: NVARC trained on puzzles generated from these tasks' descriptions; Qwen3.8 may have seen the public set
  (ARC Prize reports 33 % on it vs 42.4 % semi-private, which argues against memorisation). Small strata (12 / 6 / 6 / 8):
  only large effects are detectable. This is a mechanism-and-feasibility test, not a hidden-set estimate.

## Amendment 1 (2026-10-18, cost reasons only, no E2b result existed)
| Parameter | Pre-registered | Amended | Reason |
|---|---|---|---|
| Forced-answer thinking budgets | 16k / 32k / 48k / 64k | 8k / 16k / 24k / 32k / 48k | at E1's ~400 tok/s a hybrid can afford ~20–35k thinking tokens per hidden output and Qwen alone ~46k; 64k is unaffordable, and dropping it saves ~25 % of the run; 8k and 24k add resolution where the decision lies |
| Natural generation cap | 64k thinking | 52k completion tokens (48k + 4k answer) | same |
| Concurrent requests | not specified | 20 (E1: 16) | E1 peaked at 42 % KV-cache use with 16 running |

## Amendment 2 — plan v2 (2026-10-18 ~06:30–08:40 UTC, after the owner's audit, before any run)
Triggered by findings in the existing evidence, not by any E2b result:
- E1's "3 of 8 reproduced" was mostly missing answers: 13 of 20 low-effort outputs ended with `finish_reason: stop`
  and empty `content` (E1 kept only the content tail). vLLM 0.19's Qwen3 parser files a reply that never emits
  `</think>` entirely as reasoning, and the verified chat template opens `<think>` in the prompt. Cause unknown:
  model behaviour, FP8 KV cache (uncalibrated scales, vLLM warns), or MTP.
- The pre-registered GO rule ignored what Qwen's attempt_2 displaces; the failure rule mixed infrastructure failures
  with unparseable answers; the time fit always required Qwen on every task, even for a gated rule.
- Prefix caching runs in vLLM's experimental Mamba "align" mode (1,600-token blocks) and was never measured.

| Item | Before | Plan v2 |
|---|---|---|
| Structure | one 150-min run | **Wave 1** canary `kernels/e2b-qwen-canary/` (≤ 105 min) → owner review → **Wave 2** = this kernel (≤ 150 min) |
| Serving fidelity | assumed | Wave 1 tests FP8 KV and MTP (below); Wave 2 uses the config Wave 1 recommends |
| Answer parser | last grid in `content` | K12: last grid that is not the test input or a training input (0 of 1,248 ARC answers are); a training output only as a last resort (27 of 1,076 training answers, 0 of 172 eval answers equal one). E1's parser kept for comparison |
| Empty / unparseable early stop | scored wrong | still scored wrong for pass@1; K13: one fresh sample in the run's tail (retries start only when no first attempt is waiting, capped to finish before the deadline), analysed as a separate policy with its tokens counted |
| End-of-sequence inside thinking | trailing EOS id kept in the forced prefix | K2: dropped |
| Forced-answer failure | ends that output | K3: per budget; other budgets continue |
| Records | correct/parsed flags | K4 grids per budget; K5 where the answer went (content / reasoning only / none), last token ids, `</think>` count per forced prefix (leak check); K6 prefix-cache and spec-decode counters; K7 failure classes; K8 stop when the server dies; K9 install / probe timeouts; K10 capacity lines from the vLLM log per server config |
| Analysis | `tools/analyze_e2b.py` v1 | A1 per-output NVARC data; A2 exact realizable rules on the 32 tasks (NVARC att1+att2; att1 + Qwen everywhere with fallback to NVARC att2 when Qwen has no grid or repeats att1; vote-share gate τ ∈ {0.25, 0.4, 0.5} on each run's own share; agreement rule A9: Qwen's grid in NVARC's pool at rank ≥ 2 opens the gate); A3 120-task model estimate; A4 denominators = the task's outputs; A5 failure classes; A6 natural answers count without forcing; A7 Qwen-primary on the A3 basis; A10 time fit per rule (the gate saves Qwen time, the agreement rule needs Qwen on every task) and `--plan` table |

**Wave 1 (canary) procedure in plan v2** — one session, hard deadline 105 min, ≤ ~3.6 quota-h (in plan v3 steps 2, 4 and 5 and the low-effort re-runs are optional extras, off by default; see amendment 3):
1. Phase A, server `fp8_mtp` (E1's option 0; same fallback ladder): probes (token ids, end-of-sequence ids,
   `prompt_logprobs`, `cache_salt`, `ignore_eos`, `seed`, logprobs with token ids); capacity from the log.
2. Stress: 20 distinct ~44k-token prompts at once, 512 greedy tokens each (`ignore_eos`): KV use, preemptions,
   errors; then decode speed per request at that context (prompts cached); prefix-cache probe at 8k–32k with a
   warm-versus-cold (`cache_salt`) equality check.
3. Real outputs, all at once: 3dc255db (E1 solved it at xhigh) and 4a21e3da (an E1 reference failure; one of its
   outputs came back empty) at xhigh through the exact Wave-2 path; the 13 E1 low-effort prompts that came back empty,
   at low effort with E1's 49,152 cap. Forced requests one at a time so cache counters are attributable.
4. Fidelity probes (no `prompt_logprobs`: on 24 GB GPUs vLLM 0.19 prefills 2,048-token chunks and would compute
   full-vocabulary logits for all of them): each scored trace is cached once, then the top-20 next-token
   log-probabilities are read at positions just after cache-block boundaries (≤ 240 per trace, plus the final token).
   Up to 8 traces: empty-content low-effort replies first, then the two longest xhigh traces.
   - MTP check on phase A: sampled tokens against the target's own top-20 / top-p 0.95 distribution (z score,
     share outside the nucleus); at each empty-content stop, the target's probability of the sampled end-of-sequence.
5. Phase B: restart with `bf16_mtp` (BF16 KV cache); capacity from the log; the same probes at the same positions;
   BF16 against itself while another trace is probed (noise floor); stress test at the BF16 capacity; the low-effort
   prompts that came back empty in phase A sampled again.
6. Verdict per check (thresholds fixed now; judgment calls):

| Check | PASS | Otherwise |
|---|---|---|
| startup | `fp8_mtp` up | other config → re-project; none → FAIL |
| probes | token-id forcing, end-of-sequence ids, logprobs with token ids | FIX |
| KV stress | 0 errors, server alive, 0 preemptions, peak KV ≤ 95 % | preemptions → Wave 2 at 16 concurrent; crash → FAIL |
| speed | ≥ 22 tok/s per request at ~44k context, 20 running (all 51 outputs fit even if every trace is capped) | 15–22 PASS-PARTIAL ("neither" stratum may be cut, accepted now); < 15 FAIL |
| prefix cache | ≥ 80 % of block-aligned forced-prefix tokens from cache; warm = cold for ≥ 16 tokens | low hits → SLOW (re-project); warm ≠ cold → FAIL (disable reuse with `cache_salt`) |
| real outputs | no infra error, no leak, forced answers stop ≥ 90 % and parse ≥ 2/3 at ≥ 16k | natural `stop` with the grid only in the reasoning → FIX-THEN-GO (pre-register a rule for it) |
| FP8 KV implicated | median FP8-vs-BF16 top-1 disagreement > max(2 %, 3 × BF16 floor), or at ≥ half of ≥ 3 empty stops FP8 prefers end-of-sequence where BF16 prefers `</think>` | → Wave 2 on `bf16_mtp` (≈ half the KV capacity: ~10 concurrent long requests; split Wave 2 into two sessions) |
| MTP implicated | calibration \|z\| > 4, or > 0.5 % of sampled tokens outside the nucleus, or at ≥ half of ≥ 3 empty stops the target gave the sampled end-of-sequence < 0.1 % (or it is outside the top 20) | → Wave 2 without MTP (~2.6× slower per request: re-plan) |

If the measurement path is unchanged after Wave 1, its 3 xhigh outputs count toward the 51 and Wave 2 runs the other
48 (`E2B_SKIP_OUTPUTS`); otherwise Wave 2 runs all 51.

## Amendment 3 — plan v3 (2026-10-18, owner's decisions, completed 12:20 UTC, before any run)
| Item | Plan v2 | Plan v3 |
|---|---|---|
| Wave 1 scope | probes, 20 × 44k stress test, 3 xhigh outputs, 13 E1 low-effort re-runs, BF16 restart with probes (≤ 105 min) | **C0** startup + **C1** endpoint probes and a prefix-cache micro-probe (~1 min) + **all 18 qwen_only outputs** (12 tasks, incl. 3dc255db) in one parallel batch on `fp8_mtp`, **≤ 70 min** (≤ ~2.4 quota-h). The v2 steps remain as extras, off by default (`E2B_CANARY_STRESS / _LOW_RERUN / _PHASE_B / _MTP_CHECK`) |
| Prompt | E1's text, one newline short of the harness | byte-identical to ARC Prize's public harness (MIT; checked on all 51 prompts). Same token count; the extra newline turns token 271 "\n\n" into a "\n\n\n" token at that position |
| Forced answers | stop string only, 6,144-token cap | `stop_token_ids` = the probed end-of-sequence ids (<\|im_end\|> 248046, <\|endoftext\|> 248044; checked against `generation_config.json` on Kaggle), **3,072-token cap** |
| `--max-model-len` | 81,920 | Wave 1 **65,536** (E1's value; longest Wave-1 context 7,607 + 53,248 = 60,855); Wave 2 81,920 (longest 22,007 + 53,248 = 75,255); every natural request clamped to fit |
| MTP self-check in Wave 1 | off | **on** (owner, at launch): ≤ 3 traces (empty-content stops first, then the longest natural answer, also probed where `</think>` was emitted), ~1 min each, skipped with < 2 min left |
| Abort rules | time cap, server death | also enforced in the run (the Kaggle API cannot cancel a session without its id): no token for 5 min while requests run; a forced prefix with ≠ 1 `</think>`; ≥ 50 % of ≥ 10 forced answers ending at the 3,072 cap. Each stops vLLM at once, saves `results["abort"]` and ends the session |
| Server fallback in Wave 1 | E1 ladder (fp8_mtp, fp8, fp8_vision, bf16_vision) | **fp8_mtp only**: a slower config could not finish 18 traces in 70 min, so Wave 1 stops early instead (Wave 2 keeps the ladder) |
| Prefix-cache measurement | forced requests one at a time + global counters | `--enable-prompt-tokens-details` (per-request cached tokens; output only; started without it if a vLLM build rejects it) |
| Gate thresholds | 0.25 / 0.4 / 0.5 | **0.15 / 0.2 / 0.25 / 0.4 / 0.5** (all fixed before any Qwen result; more thresholds mean more selection, see Decision) |
| Wave-1-only analysis | — | verdict `PARTIAL` until every stratum has measured outputs (the 120-task model would otherwise use a rate of 0) |

Exact token facts (Qwen3.8 tokenizer, hash-verified; the chat-template reconstruction reproduces vLLM's prompt_tokens
on 21/21 E1 requests): prompts median 6,021, max 22,007 (d8e07eb2) over the 51 outputs; max 7,607 in Wave 1. Answers:
a 30 × 30 grid is 2,700 tokens (2,710 with a short preface and fences), 0 of 51 above 3,072 — but a 30 × 30 answer
leaves only ~360 tokens for any text before the grid; forced answers cut at the cap are counted in the verdict.
Wave-1 worst case if all 18 traces reach the 53,248 cap together: 879 of the 905 cache pages E1 measured (97 %):
no preemption expected; the startup log and the metrics confirm or refute it.

## Capacity arithmetic (from E1's log and vLLM 0.19's `kv_cache_interface.py`)
16 full-attention layers × 4 KV heads × 256 × (K, V): 64 KiB per token in BF16 (16 KiB per GPU), 32 KiB in FP8; MTP
adds one attention layer. The 48 Gated-DeltaNet layers hold a fixed state (~0.8 MB per layer per GPU). In "align" mode
each state group reserves 2 + num_speculative_tokens pages per request. E1 (FP8 + MTP-2): 11.75 GiB per GPU for the
cache, 905 pages of 1,600 tokens, 41 + 12 pages per 65,536-token request → 17.08× (vLLM's own log line). Estimates
for Wave 1 to replace with the log lines: FP8 without MTP ~20.5×; BF16 + MTP-2 (800-token pages) ~9.6×; BF16 without
MTP ~10.9×. MTP's acceptance length was ~2.8 tokens per step and decoding is latency-bound (PCIe all-reduce), so
dropping MTP costs ~2.6× per-request speed.

## Time fit before any E2b data (`python tools/analyze_e2b.py --plan`)
Hidden run 343 outputs (240 tasks), limit 10.5 h, every trace assumed to reach the budget, +1k answer tokens.
Full NVARC leaves no time for Qwen. Largest thinking budget per output with NVARC cut, at E1's measured 420 tok/s
(FP8 + MTP, 16 running) and at an estimated 500 tok/s (20 running); NVARC loss = points NVARC's attempt_2 loses on the
gated tasks if Qwen is wrong on every one of them (exact, 120 eval tasks, defiaudit / immu4989); ceiling = score if
Qwen reproduced every ARC Prize xhigh solve (NVARC alone 29.86 / 28.33):

| Qwen on | tasks gated (of 120) | share | NVARC loss (pts) | ceiling (%) | 8 of 16 views, 420 / 500 tok/s | 8 views + 64 TTT seqs (optimistic), 420 / 500 tok/s |
|---|---|---|---|---|---|---|
| every task | 120 / 120 | 1.000 | −5.28 / −3.75 | 48.19 / 48.19 | 14.1k / 17.0k | 21.0k / 25.2k |
| vote share < 0.15 | 46 / 42 | 0.367 | −1.25 / 0.00 | 38.75 / 35.83 | 40.2k / 48.0k | 59.1k / 70.6k |
| vote share < 0.2 | 64 / 51 | 0.479 | −1.94 / −1.25 | 43.61 / 36.81 | 30.5k / 36.5k | 45.0k / 53.8k |
| vote share < 0.25 | 72 / 66 | 0.575 | −1.94 / −1.67 | 45.28 / 42.36 | 25.3k / 30.3k | 37.3k / 44.6k |
| vote share < 0.4 | 88 / 89 | 0.738 | −3.61 / −2.92 | 48.19 / 48.19 | 19.5k / 23.4k | 28.9k / 34.6k |
| vote share < 0.5 | 95 / 96 | 0.796 | −4.44 / −2.92 | 48.19 / 48.19 | 18.0k / 21.6k | 26.7k / 32.0k |
A 48k budget fits only at share < 0.15 with NVARC at 8 views and ~500 tok/s, or with the optimistic NVARC cut; the
price is the ceiling (38.75 / 35.83 instead of 45.28 / 42.36 at 0.25). Which side wins depends on how accuracy grows
with the budget, which is what E2b measures.
Two rollouts per output halve these; BF16 + MTP (~250 tok/s est.) roughly halves them too. The agreement rule needs
Qwen on every task. The hidden-set gate share is probably higher than on eval (NVARC is contaminated on eval).

## Method (`kernels/e2b-qwen-budget-curve/e2b_qwen_budget_curve.py`, Wave 2)
1. Same weight verification (81 files, byte-identical to `Qwen/Qwen3.8-27B-FP8` @ 017b9c7), hash-checked extra wheels,
   isolated vLLM install and server-option ladder as E1 (tests check they are identical). vLLM is installed in `/tmp`
   when there is room.
2. Same prompt and sampling as E1 (temperature 1.0, top-p 0.95, top-k 20 = generation_config.json and the model card's
   thinking-mode settings). The prompt equals ARC Prize's public harness template except one newline (51/51 checked).
3. One xhigh request per output, Qwen-only stratum first, at most 20 at a time; natural answer within 52k tokens.
4. For each budget below the reasoning length: a greedy answer from the first B reasoning tokens with `\n</think>\n\n`
   appended, built from the exact generated token ids when the server returns them, otherwise by re-tokenising the
   reasoning text; natural answers only if neither path works (probed at start-up).
5. Records machine facts, vLLM metrics every 15 s, every answer and grid, and the full reasoning text and token ids
   (`e2b_traces.jsonl`).

## Tests (`tests/test_e2b_harness.py`, `tests/test_e2b_v2.py`, `tests/test_analyze_e2b.py`; mock `tests/mock_openai_server.py`)
- Design, weight hashes, extra-wheel hashes, prompt and option ladder identical to the pre-registration / E1.
- End to end in both forcing modes; truncation per budget; a trace cut at the cap; a server error; a two-output task.
- K2 end-of-sequence dropped; K3 one failed budget; K12 echoes; K13 retry only in the tail and pass@1 unchanged; K8
  dead server; K10 capacity lines parsed from E1's real log; calibration separates a fair sampler from a greedy one;
  verdicts attribute FP8 / MTP; the whole canary against two mock servers (FP8 and BF16 numerics).
- Analysis: rules on single outputs; the model reproduces the exact ceilings (48.19 / 45.28 / 42.36 / 29.86 / 24.58);
  time fit; GO-hybrid, NO-GO, infrastructure failures and a too-slow run each give the written verdict.
- Plan v3: the prompt is byte-identical to the harness on all 51 outputs; forced requests carry the end-of-sequence
  stop ids and the 3,072 cap; a full-reasoning rescue counts at every budget at or above the reasoning length;
  natural requests fit the context; lean Wave 1 starts every output at once with its 70-min / 65,536 defaults and
  no extras; Wave-1-only data gives PARTIAL; the 0.15 / 0.2 gates are evaluated.

## Cost and risk
Plan v3: Wave 1 ≤ 70 min (≤ ~2.4 quota-h), Wave 2 ≤ 150 min for the other 33 outputs (≤ ~5.2 quota-h incl. ~2–5 min
container overhead; 4×L4 bills double, E1 confirmed it), plus queue waits. (Plan v2's Wave 1 was ≤ 105 min.) A 15-minute
canary cannot test 48k-token behaviour on real traces: setup alone is 10.7 min, and a real xhigh trace needs 20–32 min
to reach 36–53k tokens at ~28 tok/s per request. Residual risks: vLLM behaviour on real hardware (Wave 1 checks it);
a 12-task key stratum detects only large effects; forcing an answer is not identical to a natively budgeted run
(vLLM 0.19 has `thinking_token_budget` with `--reasoning-config`, a candidate for the deployed hybrid).

## Decision — run `python tools/analyze_e2b.py <wave 2 results> [<wave 1 results>]`
| | Pre-registered (kept) | Amended (plan v2) |
|---|---|---|
| (a) reproduction | ≥ 5 of 12 Qwen-only tasks fully solved at some budget b | kept |
| (b) time | NVARC (1.0 / 0.65 / 0.5) + Qwen at b on every hidden output ≤ 10.5 h | computed for the rule that would be deployed (gated share for the gate; every task for the agreement rule) |
| (c) failures | ≤ 2 of 51 "fail or unparseable" | ≤ 2 **infrastructure** failures; unparseable answers are wrong answers at that budget (reported per budget); outputs not run before the deadline make the run inconclusive unless they are in "neither" |
| (d) net gain | — | **new:** model-based 120-task gain of the fitting rule, minus the NVARC cut the fit needs, ≥ **+2.0 pts** in every NVARC run, and ≥ 0 on average at the one-sided 80 % lower bound of the reproduction rate |
| (e) direct check | — | **new:** on the 32 tasks, exact per output, the rule wins at least as many tasks as it loses against NVARC att1+att2 in every run |
| Qwen-primary | Qwen ≥ NVARC + 3 of 32 tasks | model-based: Qwen alone (one attempt) ≥ NVARC + 3 pts in every run, and fits alone |
| Inconclusive | — | point estimate passes (d) but the lower bound fails → the owner decides on a second sample of the 18 ARC-Prize-solved tasks |
The 120-task model applies Qwen's reproduction rate (per stratum, from the sample) to the exact per-output NVARC
attempts of all 120 tasks, counts no Qwen solve outside the tasks ARC Prize's Qwen solved (conservative), and uses the
measured rates of no grid, duplicate of attempt_1 and pool matches. Why not the population-weighted sample score:
one "neither" task weighs 6.35 pts, more than the effect being tested. +2.0 is a judgment call (low end of the
±2–4-pt rerun noise; it must pay for an integration run).

## Results (verdict NO-GO)

**Runs.** Wave 1 `abijit111/e2b-qwen-canary` v1: the 18 qwen_only outputs in one batch, 20 concurrent, 70-min cap,
2.11 quota-h. Wave 2 `abijit111/e2b-qwen-budget-curve` v1: the other 33 outputs; owner's changes before the run:
`--max-num-seqs` / client pool 30 instead of 20, and the skip list of Wave 1's 18 outputs (cap 150 min kept after a
KV/time simulation); 4.84 quota-h. Artifacts: `reference/e2b-wave1/` (incl. the source as pushed) and
`reference/e2b-wave2/`. No abort rule fired, no server error, no `</think>` leak in the 196 forced prefixes.

| Outputs correct (merged) | n | 8k | 16k | 24k | 32k | 48k | tasks fully solved at 48k |
|---|---|---|---|---|---|---|---|
| qwen_only | 18 | 0.11 | 0.17 | 0.28 | 0.44 | 0.61 | 5 / 12 |
| both | 8 | 0.12 | 0.12 | 0.12 | 0.12 | 0.50 | 3 / 6 |
| nvarc_only | 10 | 0.00 | 0.10 | 0.10 | 0.20 | 0.40 | 2 / 6 |
| neither | 12 of 15 | 0.00 | 0.00 | 0.08 | 0.08 | 0.08 | 0 / 8 |

- (a) reproduction: 0 / 1 / 1 / 3 / 5 of 12 qwen_only tasks at 8k / 16k / 24k / 32k / 48k (natural answer: 4) — passes
  at 48k only, exactly at the threshold; the fifth task needs the 48k forced answer of a trace cut at the cap.
- Mechanics: 0 empty-content stops at xhigh (E1's symptom was at low effort; its cause was never isolated). Forced
  answers stop on the probed end-of-sequence ids; 5 of 196 hit the 3,072 cap, all large grids written with extra
  spaces (scored wrong). The K12 echo filter changed no answer's correctness; K13 retries 0. The MTP self-check did
  not run (scheduled after the batch, 9 s short of its time gate).
- Token use: tasks Qwen fails run to the cap — 5 / 18 Wave-1 and 18 / 30 finished Wave-2 traces reached 53,248 tokens.
  Decode tokens per output at 48k: qwen_only 37.3k, both 38.9k, nvarc_only 44.2k, neither 48.3k.
- KV and throughput: the pool is 905 blocks of 1,600 tokens and a request holding L tokens uses ceil(L / 1600) + 12
  (Mamba state) blocks; this matches vLLM's 17.08× / 14.14× capacity lines and Wave 1's measured KV use (model reads
  ~5 pts high), so at most ~18 full-length requests fit. Wave 1 (≤ 18 running, 0 preemptions): 321 tok/s median with
  ≥ 8 running, 381 at 18, 20 tok/s per request. Wave 2 (30 running): KV 100 % at 47 min, 80 preemptions, 161 tok/s,
  11.9 per request; generation ran 133 min to the stop-new-work point and da515329_0, e12f9a14_0, e12f9a14_1
  ("neither") timed out.

**Decision** (`python tools/analyze_e2b.py reference/e2b-wave1/e2b_results.json reference/e2b-wave2/e2b_results.json`):
**NO-GO.** With Wave 2's throughput (the analyzer takes the last file's) nothing at 24k or above fits at any gate; the
3 timeouts count as infrastructure failures (> 2), although the text of (c) tolerates deadline cuts in "neither".

**Sensitivity, not pre-registered** (Wave 1's preemption-free 321 tok/s; files in the order wave2, wave1): one candidate
passes (a), (d) and (e) — 48k, gate < 0.15, NVARC at half runtime (8 views + 64 TTT sequences; cost unmeasured,
assumed −1.3): net +3.8 / +3.3 pts (80 % low +2.7 / +2.5), 32-task wins–losses 5–0 / 2–0. Its time margin is ~2 %:
weighted by the outputs the gate routes (69 % "neither"), Qwen needs 5.15 of 5.25 h, and it stops fitting above a
37.4 % gate share (eval 36.7 %; the hidden share is likely higher). With measured inputs only, the best fitting cell is
24k / gate < 0.15 / 8 of 16 views: +0.6 / +0.8 (80 % low −0.2 / +0.2). Owner, 2026-10-19: NO-GO accepted (a timeout
scores zero); the final architecture is NVARC alone.

**Lessons.** (1) On Kaggle 4×L4 the KV pool, not compute, bounds Qwen3.8-27B on long traces: ≤ ~18 full-length
requests; more concurrency causes recompute thrash, not throughput. (2) Tasks the model fails consume the whole budget,
so a time fit must be weighted by the routed population, not by the sample. (3) A cap sized on solved tasks
underestimates the runtime: Wave 2 needed 145 of its 150 minutes.
