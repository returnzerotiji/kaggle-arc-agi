# E3 — model-probability near-miss repair for NVARC (run 2026-10-19: NO-GO; closed)

Status 2026-10-19: drafted after the owner's decision that the final architecture is NVARC alone (before any E3 code);
the owner approved the five GO rules the same day; implemented and tested locally (`kernels/e3-repair-probe/`,
`tests/test_e3_probe.py`, 15 tests); not pushed — the push needs the owner's separate approval. Evidence:
`analysis/2026-10-19/` (CPU, two public full-eval runs).

## Why
- NVARC has no repair step. Pipeline (`kernels/nvarc-baseline-2026`, `arc_solver.py`): per-task LoRA TTT (r 256, 128
  steps) → DFS that keeps every output whose sequence probability exceeds 0.2 in a view (16 views) → each distinct grid
  scored by its mean NLL under 8 augmentations → kgmon (occurrences − mean NLL) top-2.
- Headroom: unsolved outputs with a top-2 candidate 1–3 cells from the truth: 9 (defiaudit) / 11 (immu4989), 7 in both.
  Repairing all of them would give 29.86 → 35.97 % / 28.33 → 36.11 % (a ceiling of +6.1 / +7.8 pts, not a forecast).
- Cheap repairs already failed (D2, `notes/2026-10-18_research_review.md` §4): per-cell consensus 0 new solves (−2 / −1
  as attempt_2), symmetry 0; 23/138 and 46/144 wrong cells have full cross-candidate agreement. A repair driven by the
  model's own probabilities is the only variant left untested (E3 in §5 of that review).

## Hypothesis (one)
Under the task's own TTT adapter, a budget-limited greedy repair — single-cell edits at a grid's least-confident cells,
kept only when NVARC's 8-augmentation NLL improves — recovers near-miss outputs exactly without changing correct answers.

## Data (fixed now)
- 13 near-miss outputs (union of both runs): 1ae2feb7_1, 28a6681f_0, 2b83f449_0, 31f7f899_0, 35ab12c3_0, 3dc255db_0,
  4a21e3da_1, 58490d8a_0, 800d221b_0, 8e5c0c38_0, 8f215267_0, 8f3a5a89_0, dd6b8c4b_1. Starting grid = that run's
  near-miss candidate (defiaudit's when both runs have one), embedded in the kernel.
- 13 controls, by rule (first 13 single-output tasks that both runs solve at top-1, by task id): 135a2760, 1818057f,
  45a5af55, 53fb4810, 58f5dbd5, 6e453dd6, 7666fa5d, 7b0280bc, 7b80bb43, 7c66cb00, 80a900e0, 8b9c3697, 981571dc
  (vote shares 0.07–1.0). Starting grid = the correct top-1.
- Contamination: NVARC trained on puzzles generated from these tasks' descriptions, so confidences are inflated; a pass
  is necessary, not sufficient, for the hidden set. 13 + 13 outputs detect only large effects.

## Method (one 4×L4 session, new kernel; the submission notebook is not touched)
NVARC's code and TTT configuration unchanged on the 26 tasks; no DFS decoding. Per target output, with that task's
adapter:
1. Per-cell confidence: the mean, over NVARC's 8 scoring augmentations, of the log-probability of each cell's token in
   the grid (teacher-forced; token positions mapped back to cells through each augmentation).
2. Localisation: are all wrong cells of the near-miss among its 8 least-confident cells?
3. Preference: is the truth's mean 8-augmentation NLL lower than the near-miss's?
4. Repair R (the budget configuration a submission could afford): at most 3 rounds; each round scores the 4 single-cell
   edits (the 4 least-confident cells, the model's most probable other colour at each) and keeps the best one if it
   lowers the mean NLL; stops when none does. Recorded: exact recovery, any change to a control, seconds per output.
   Free diagnostics from the same passes (replacing the R+ search drafted earlier, which would have cost ~4× R):
   each wrong cell's confidence rank and the truth colour's rank among the other colours at that cell.

Implementation, fixed before any run (`kernels/e3-repair-probe/`, notebook built by `tools/make_e3_notebook.py`):
- NVARC's own pattern: the notebook writes NVARC's `arc_loader.py` and `arc_solver.py` byte-identical to the
  submission notebook's cells, then `e3_repair_probe.py`, and runs it with NVARC's environment variables; same docker
  image, unsloth utility kernel, model, 4×L4, private, no internet. 4 GPU workers take tasks longest first.
- TTT and model set-up are copied from `arc_solver.worker`; tests parse NVARC's source and require identical LoRA and
  training arguments and the same TTT statements. No DFS decoding.
- Scoring views: NVARC's 8 views per grid, with the seed fixed per output (crc32 of the output key) instead of NVARC's
  per-process `hash()`, so the start grid, the truth and every edit of an output share the same 8 views.
- Per-cell probabilities come from the same forward passes as the NLL (the reply logits at each cell's token), mapped
  back to the original cells and colours with NVARC's `ArcDataset.invert_mod`; the run stops if the tokenizer does not
  give one token per cell. Tests plant mapping bugs to show the checks catch them.
- **Amendment (owner's option B, 2026-10-19, before any E3 run):** (5) is judged on R's cost in a submission — the
  start grid's 8-view pass excluded (NVARC already scores every candidate) and near-misses weighted at their real
  frequency, 10 of 172 outputs, instead of the sample's 13 of 26 — against the same 25 s. Reason: the pre-run forecast
  below showed the first measure (mean over the 26 outputs, start pass included) would fail whenever repair works.
  That first measure is still reported.
- In-run safeguards: a worker gives up at once if the previous one failed to start (instead of waiting to the cap),
  and stops after 2 consecutive whole-task failures (e.g. TTT out of memory).
  Any output not measured (error, deadline) makes the run INCONCLUSIVE; values are still reported.
- Pre-run forecast from NVARC's own logged scoring times (one candidate = 8 passes, median 4.1–4.3 s on these tasks,
  up to 15 s): the approved measure (5) ≈ 24 s if every output stops after round 1 and ≈ 40 s if near-misses use all
  3 rounds — so a repair that works would likely fail (5); the submission measure ≈ 25 s (a repair costs ~4 edit
  scorings even when nothing is repaired, and the big-grid controls dominate: 4 × ~6 s), i.e. right at the threshold.
  Raised with the owner before any run (2026-10-19). Session ≈ 35 min (TTT ≈ 21 min on 4 GPUs), ≈ 1.2 quota-h.
- Session cap 75 min, no new task in the last 4 min. The decision is computed in the kernel and recomputed by
  `tools/analyze_e3.py` from the saved records.

## Decision (fixed now)
GO — build R plus the early stop below into the submission notebook, then gate it with one full paired eval run — only
if all hold: (1) ≥ 50 % of the 13 near-misses localised and (2) truth preferred in ≥ 70 % (both pre-registered
2026-10-18); (3) R recovers ≥ 4 of 13 exactly; (4) R changes 0 of 13 controls; (5) R costs ≤ 25 s per output.
(1)–(2) pass but (3)–(5) fail → report, no build. Otherwise NO-GO for repair.
Follow-up gate (fixed now): one full eval run with R applied to the run's own candidates, compared with kgmon on the
same candidates: net ≥ +3 outputs, ≤ 1 loss, and total runtime no longer than the unmodified notebook's.

## Cost
≈ 10 min setup + 26 tasks × (≈ 160 s TTT + ≈ 60–120 s probe) / 4 GPUs ≈ 35–45 min session ≈ 1.2–1.5 quota-h.
Budget for R in a submission: ≤ 25 s × ~240 low-share hidden outputs ≈ 0.4 h of 4×L4 wall time, paid for by the early
stop (≈ 0.57 h saved, measured below).

## Related measured facts (CPU, 2026-10-19)
- Early stop after the 8 non-transposed views when every output's 8-view vote share ≥ 0.5: 0 solved outputs lost in
  either run (1 gained), saves 1.25 / 1.03 GPU-h per eval run ≈ 0.57 h of the 240-task hidden run.
- Lowering NVARC's 1,200-s per-task cap is not free: 900 s loses 2 / 1 solved outputs, 700 s loses 5 / 3.
- 12 / 16 outputs per run get no candidate at all (the model never exceeds p = 0.2 in any view; time is not the cause)
  and 12 / 9 have an empty attempt_2: a lower-threshold fallback DFS for those slots is a separate, unmeasured lever.

## Results (2026-10-19, `abijit111/e3-repair-probe` v1; verdict NO-GO)
Run: pushed 12:51 UTC, 1,694 s session, 26 / 26 outputs measured, no errors, ~0.97 quota-h. Unsloth 2025.9.7,
transformers 4.55.4, peft 0.17.1, torch 2.8.0, NVIDIA L4 per worker; tokenizer layout check passed (one token per cell).
TTT 83–866 s per task (median 162 s). Artifacts: `reference/e3/`; decision recomputed by
`python tools/analyze_e3.py reference/e3/e3_results.json` (identical to the kernel's).

| Criterion | Threshold | Result | |
|---|---|---|---|
| (1) near-misses whose wrong cells are all among the 8 least-confident | ≥ 50 % | 6 / 13 = 46 % | fail |
| (2) truth preferred by the 8-view NLL | ≥ 70 % | 3 / 13 = 23 % | fail |
| (3) repair R recovers the truth exactly | ≥ 4 / 13 | **0 / 13** | fail |
| (4) controls changed by R | 0 / 13 | **0 / 13** | pass |
| (5) R's submission cost (option B) | ≤ 25 s | 23.5 s (first measure 25.6 s, max 73.7 s) | pass |

Mechanism (the decisive finding):
- For 10 of 13 near-misses the task's own TTT model gives the near-miss a **higher likelihood than the truth**
  (truth − near-miss NLL +0.8 to +18.4 nats; e.g. dd6b8c4b_1 +18.4, 35ab12c3_0 +12.6, 1ae2feb7_1 +8.7). These are
  beliefs of the model (rule-level errors, as D2 found), not uncertainty — no repair guided by NVARC's likelihood can
  reach the truth, and selection by that likelihood cannot either.
- For the 3 where the truth is preferred (8e5c0c38_0 −3.6, 8f3a5a89_0 −3.0, 4a21e3da_1 −2.9), the wrong cells form a unit
  (a pair, a 3-cell column): every single-cell fix makes the grid worse (+6.3 to +12.3 nats), only the joint fix
  wins, so a greedy single-cell search cannot cross the barrier. A joint-segment repair could at most reach these 3
  (< 4, post hoc on 3 examples) — not pursued.
- At every wrong cell the truth colour is the model's most probable alternative (rank 1 in all 30 cells), yet the
  whole-grid likelihood still favours the near-miss: the errors are consistent with the model's reading of the task.
- Controls: no edit was accepted; the best single edit on a correct grid cost ≥ +2.8 nats. R changed one near-miss
  (8f215267_0) at a cell that was not wrong.
- Contamination makes eval confidences optimistic; on hidden tasks the model is no more likely to prefer the truth.

Decision: NO-GO for near-miss repair (pre-registered). The +6.1 / +7.8-pt ceiling is not reachable through NVARC's own
probabilities. The early stop measured on 2026-10-19 (0 solves lost, ≈ 0.57 h saved) remains a separate safety option.
