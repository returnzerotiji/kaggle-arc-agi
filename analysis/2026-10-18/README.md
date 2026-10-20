# Analyses of 2026-10-18 (CPU only, no Kaggle GPU quota used)

Scratch analyses from the research review in `notes/2026-10-18_research_review.md`, copied here so they survive the
session. All read-only except the downloaders, which write only into the folder you pass them.

Inputs not stored in the repository (re-download them before re-running):
- Candidate dumps of two complete NVARC evaluation runs, published as notebook outputs:
  `defiaudit/arc-agi2-lb33-89-minimal-perfpatch` (1,869 files) and `immu4989/arc26-adaptation-integrity-paper`
  (1,857 files). Download: `python parallel_download.py <owner/notebook> '^inference_outputs/' <empty folder>`.
  They are third-party pickles: load them only through `tools/rerank_candidates.py` (restricted unpickler).
- `dragoctlin/arc-selection-stability-vs-likelihood` output `candidates.json` (plain JSON, 40 tasks).
- Leaderboard CSV: `kaggle competitions leaderboard -c arc-prize-2026-arc-agi-2 --download`.

| Script | What it does | Key result (eval set; contaminated for NVARC — relative use only) |
|---|---|---|
| `kaggle_status.py` | GPU quota, submission limits, competition settings via the Kaggle API | 30 h/week GPU, 0 used, reset 2026-10-24 00:00; 1 submission/day |
| `get_competition_pages.py` | Official competition pages (rules, evaluation, code requirements) via the Kaggle API | rules quoted in the research notes |
| `scan_outputs.py`, `list_outputs_full.py`, `parallel_download.py`, `validate_dump.py` | find / list / download / integrity-check public notebook outputs | 2 complete eval candidate dumps found |
| `huikang_rows.py` | parse the saved leaderboard-history page per team (scores only on new-best days) | — |
| `failure_anatomy.py` | near-miss distances; coverage by output size vs Qwen3.8 xhigh | 108/172 outputs never generated in 2 runs; Qwen strongest on small outputs |
| `nearmiss_rank.py` | near-misses per run and their kgmon rank | per run 13–14 outputs ≤3 cells off (5–8 are top-1) |
| `d2_analysis.py` | D2: near-miss grids, cross-candidate agreement as confidence, cheap repairs | agreement AUC 0.89 / 0.80; consensus repair 0 new, −2/−1 paired; symmetry repair 0 |
| `view_budget.py` | decode-budget simulation (8 vs 16 views, two adapters, NVARC+ attempt rule) | NVARC+ not better than one 16-view run |
| `extra_analysis.py` | run-to-run discordance, single-candidate outputs, calibration | union of 3 runs 52 outputs vs 44–48 single |
| `routing.py`, `routed_set.py`, `d1_checks.py` | D1: size routing, cross-validated threshold, NVARC/Qwen complementarity, runtime | phi 0.07; out-of-fold routing gain only +0.6 to +1.7 pts |
| `e2b_selection.py`, `e2b_stratified_selection.py` | first two E2b sample drafts | both rejected as unrepresentative (12–24 tasks too noisy) |
| `e2b_design.py` → `e2b_design.json` | pre-registered E2b design: strata by (ARC Prize Qwen xhigh solved?) × (NVARC solved?) | 32 tasks / 51 outputs |
| `nvarc_outcomes.py` → `nvarc_eval_outcomes.json` | per-task NVARC credit (attempt_1 alone, both attempts) and confidence (top-candidate vote share) for the 3 runs; input of the v1 analysis | attempt_1 alone 24.6–25.0 %, both 27.4–29.9 %; 72/120 tasks have share < 0.25 and NVARC fully solves only 6 of them |
| `nvarc_per_output.py` → `nvarc_eval_per_output.json` | per output and run: attempt_1 / attempt_2 correct and grids, vote share, the whole candidate pool in kgmon order; per task: outputs, ARC Prize xhigh result, E2b stratum; input of `tools/analyze_e2b.py` v2 | attempt_2-only solves 10 / 6 / 5 outputs (5.28 / 3.75 / 2.36 pts); correct grid in the pool at rank ≥ 3 in 11 / 7 outputs |
| `icecuber_driver.py`, `icecuber_score.py` | D3: run icecuber (MIT, top-quarks/ARC-solution) locally per output with timeout and peak memory; score top-2 | see research notes |
| `nbdiff.py`, `nbsummary.py`, `logsum.py` | inspect public notebooks and their logs | — |

Parser bug found and fixed on 2026-10-18: the ARC Prize Qwen3.8 page has an ARC-AGI-1 table after the ARC-AGI-2 table;
early versions of these scripts read past it. After the fix every ARC-AGI-2 number above was unchanged (re-run).
The tracked `tools/complementarity_qwen_nvarc.py` was already correct.
