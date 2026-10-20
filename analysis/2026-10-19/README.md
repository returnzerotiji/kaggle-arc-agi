# Analyses of 2026-10-19 (CPU only, no Kaggle GPU quota used)

NVARC lever analysis after E2b's NO-GO (final architecture = NVARC alone). Inputs not stored in the repository: the two
public full-eval NVARC runs' per-view candidate dumps and logs (download as in `analysis/2026-10-18/README.md`:
`defiaudit/arc-agi2-lb33-89-minimal-perfpatch` v38 and `immu4989/arc26-adaptation-integrity-paper`). Third-party
pickles are loaded only through `tools/rerank_candidates.py` (restricted unpickler). Eval is contaminated for NVARC:
relative use only.

| Script | What it does | Key result (defiaudit / immu4989) |
|---|---|---|
| `nvarc_timing.py` | per-task time split from the run logs (TTT, decode+score), by task vote share | 20.8 / 20.4 GPU-h per 120 tasks; TTT 32 / 33 %, decode+score 67 / 66 %; share < 0.25: 72 / 66 tasks use 64 / 58 % of GPU time and 6 / 6 are solved; the 8 tasks hitting the 1,200-s cap use 14 % and 2 / 0 are solved |
| `nvarc_levers.py` | selection by share bucket; early stop after the 8 non-transposed views; lower per-task caps (NVARC's own kgmon on the remaining views) | early stop at 8-view share ≥ 0.5: 0 solved outputs lost (1 gained in immu4989), saves 1.25 / 1.03 GPU-h (≈ 0.57 h of a 240-task hidden run); cap 900 s loses 2 / 1 outputs (−1.25 / −0.42 pts), cap 700 s loses 5 / 3 (−2.92 / −1.67) |
| `nvarc_slots_near_misses.py` | empty attempt slots; near-miss repair ceiling; the E3 target and control sets | no candidate in any view: 12 / 16 outputs (none in capped tasks: the model never exceeds p = 0.2); one candidate: 12 / 9; unsolved outputs with a top-2 candidate 1–3 cells off: 9 / 11 (7 shared) → 29.86 → 35.97 % / 28.33 → 36.11 % if all were repaired |

Run (paths as in the scripts' docstrings): e.g.
`python -I analysis/2026-10-19/nvarc_levers.py tools data/arc-prize-2026 analysis/2026-10-18/nvarc_eval_per_output.json <defiaudit views> <defiaudit log> <immu4989 views> <immu4989 log>`.
