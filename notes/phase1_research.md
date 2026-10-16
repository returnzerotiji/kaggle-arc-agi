# Phase 1 — Research notes (2026-10-16)

Status legend: **[VERIFIED]** = checked against official files or a primary source today.
**[SECONDARY]** = consistent third-party copy of an official page. **[UNVERIFIED]** = search snippet only.
**[HYPOTHESIS]** = our own guess, must be tested.

---

## 1. Competition facts

| Item | Fact | Status / source |
|---|---|---|
| Format | Kaggle *code* competition: you submit a notebook; Kaggle re-runs it on hidden tasks | [SECONDARY] Kaggle overview copy (S3) |
| Runtime | CPU or GPU notebook ≤ 12 hours | [SECONDARY] S3 |
| Internet | Disabled during the run → no GPT/Claude/Gemini APIs | [VERIFIED] S1, S2 |
| External data/models | Allowed if freely and publicly available (incl. pre-trained models) | [SECONDARY] S3 |
| Hardware | Standard Kaggle GPUs (T4x2, P100) plus **L4x4 (96 GB)** for this competition; L4x4 consumes GPU quota at 2× rate | [SECONDARY] S3 |
| Output file | `submission.json` | [SECONDARY] S3 + matches `sample_submission.json` [VERIFIED] |
| Attempts | Exactly 2 (`attempt_1`, `attempt_2`) per test input; both keys required | [SECONDARY] S3 + sample file [VERIFIED] |
| Scoring | A test output scores 1 if either attempt matches the ground truth exactly (shape + every cell), else 0. "The final score is the sum of the highest score per task output, averaged over the total number of task test outputs." → **every test output weighs the same**; a task with 2 test inputs counts twice | [SECONDARY] S3 (verbatim), consistent with S2 |
| Hidden test set | Probably 240 tasks: ~50 % scored on the public leaderboard, the rest on the final private leaderboard | [INFERRED] from the 240-task placeholder, the 2025 setup (120 semi-private + 120 private, S5), and the leaderboard note "~50 % of the test data" |
| Entry deadline | **Oct 26, 2026, 23:59 UTC** (accept the rules before this) | [SECONDARY] S3 |
| Team merger deadline | Oct 26, 2026, 23:59 UTC | [SECONDARY] S3 |
| **Final submission deadline** | **Nov 2, 2026, 23:59 UTC** | [VERIFIED] S2 (date) + S3 (time) |
| Results | Dec 4, 2026 | [VERIFIED] S2 |
| Open source | Prize-eligible solutions must be open-sourced (own code: CC0 / MIT-0 style) | [VERIFIED] S2 |
| Daily submission limit | Not found | **CHECK on the Kaggle Rules tab** |
| Prize structure | Conflicting versions between pages (progress/grand/bonus). Not relevant to our plan | conflicting |

## 2. Data facts (from `arc-agi_*.json` in the official zip)

All [VERIFIED] by a scratch script run on the zip today.

| File | Size | Contents |
|---|---|---|
| `arc-agi_training_challenges.json` | 4.0 MB | 1000 tasks, 1076 test inputs |
| `arc-agi_training_solutions.json` | 0.66 MB | answers for the 1076 training test inputs |
| `arc-agi_evaluation_challenges.json` | 0.98 MB | 120 tasks, 172 test inputs |
| `arc-agi_evaluation_solutions.json` | 0.22 MB | answers for the 172 evaluation test inputs |
| `arc-agi_test_challenges.json` | 1.0 MB | **placeholder**: 240 tasks, all copied from *training*; 259 test inputs. Replaced by hidden tasks when Kaggle scores a notebook |
| `sample_submission.json` | 20 KB | correct schema; 240 tasks in the same order as the test file; every attempt is `[[0,0],[0,0]]` |

- Task = `{"train": [{"input": grid, "output": grid}, ...], "test": [{"input": grid}, ...]}`.
  Test items have **no** `output` key in the challenge files.
- Solutions file = `{task_id: [output_grid_for_test_1, output_grid_for_test_2, ...]}`.
- Grid = list of rows; each row a list of ints 0–9 (colors). Sides range 1–30. No ragged/invalid grids found.
- Train pairs per task — training: 2:158, 3:575, 4:189, 5:49, 6:18, 7:8, 8:2, 10:1; evaluation: 2:34, 3:62, 4:17, 5:6, 6:1.
- Test inputs per task — training: 1:931, 2:63, 3:5, 4:1; evaluation: 1:71, 2:46, 3:3.
- Output shape equals input shape in every train pair: training 680/1000 tasks, evaluation 81/120.
- Training and evaluation task IDs do not overlap.
- Evaluation tasks are much bigger: median test-input size 482 cells vs 144 in training;
  78 % of evaluation tasks have a test-input side ≥ 20, vs 22 % of training tasks.

**Consequences for us**
1. Running a notebook locally on the placeholder test file measures *training* tasks — meaningless as a score.
2. Any model trained on the training set will look artificially good on the placeholder.
3. Our honest validation set is the 120 evaluation tasks (172 outputs). It is small, so we must not tune on it constantly.

## 3. Prior results and approaches

| Result | Status / source |
|---|---|
| ARC-AGI-2 semi-private scores (May 2025): o3-mini (High) 3.0 %, o3 (Medium) 3.0 %, ARChitects 2024 (test-time training) 2.5 %, o4-mini 2.4 %, **icecuber 2020 (brute-force C++ DSL search) 1.6 %**, Claude 3.7 0.9 %. Authors: scores < 5 % are "generally not meaningful" | [VERIFIED] S4 |
| ARC-AGI-2 design goals: less brute-forcible; multi-rule and multi-step composition; context-gated rules; symbols defined in-context | [VERIFIED] S4 |
| ARC Prize 2025 Kaggle private scores: NVARC 24.03 %, the ARChitects 16.53 %, MindsAI 12.64 %, Lonnie 6.67 %, G. Barbadillo 6.53 % | [VERIFIED] S6 |
| NVARC: synthetic data + test-time training of a fine-tuned ~4B model (Qwen-based), plus TRM components; public LB 27.64 % | [VERIFIED] S6, S7 |
| ARChitects 2025: 2D-aware masked-diffusion LLM, recursive self-refinement, "perspective-based" candidate scoring | [VERIFIED] S6 |
| 2025 paper awards: TRM (~7M params, ~8 % ARC-AGI-2), SOAR (self-improving evolutionary program synthesis), CompressARC (76K params, no pretraining, ~4 % ARC-AGI-2, ~20 min/puzzle on one RTX 4070) | [VERIFIED] S6 |
| Main 2025 theme: "refinement loops" — test-time training, evolutionary program synthesis with explore-then-verify | [VERIFIED] S5 |
| Overfitting warning: organizers believe ARC-AGI-1/2 are being overfit via public data; semi-private tasks carry leakage risk | [VERIFIED] S5 |
| 2025 winners' notebooks are public (links in S6) | [VERIFIED] S6 |
| **2026 public leaderboard** (snapshot 2026-10-16): 1 Tufa Labs 88.06, 2 Yi-Chia Chen 83.89, 3 rabbithole 80.56, 4 nvbanana 77.08, …, 10 ibyyue 65.56; 2,951 teams; medal lines at ranks 15 / 147 / 295 | [VERIFIED] two sources agree: ARC Prize X post (Oct 9: "High Score 88.06 % by @tufalabs") + tracker S8 |
| Public 2026 notebooks reportedly score ~30–34 % (e.g. titles "ARC AGI2 LB33.89 Minimal Perfpatch", "ARC AGI 2 Neuro Symbolic Cognitive Engine"); an agent notebook using a 27B open-weight Qwen model ~15.7 % | [UNVERIFIED] search snippets of Kaggle's Code tab (page needs JavaScript) — **verify in a browser** |

## 4. Hypotheses to test (with decision criteria)

- **H1** — A hand-written DSL with "verify on every demonstration" solves a visible share of *training*
  tasks but ≤ 3 % of *evaluation* outputs. Supported if eval ≤ 3 % while training ≥ 10 %; rejected if eval ≥ 5 %.
- **H2** — Most of the score we can reach before Nov 2 comes from reproducing a strong public
  (test-time-training / LLM) notebook, not from our own DSL. Supported if the reproduced notebook's
  leaderboard score is ≥ 10× our DSL's.
- **H3** — DSL and neural solvers are complementary: giving a verified DSL program an attempt slot adds
  ≥ 1 solved evaluation output to the neural solver. Measured by comparing solved-output sets.
- **H4** — Local evaluation-set scores of public pre-trained models can be inflated if those models were
  trained on the public evaluation tasks. Check each model's training data before trusting local numbers.

## 5. Plan and milestones (17 days)

| Dates | Milestone | Done when |
|---|---|---|
| Oct 16–17 | M0: review Phase 1; confirm competition entry on Kaggle | user confirms "Joined" status |
| by Oct 18 | M1: project skeleton, loader, submission writer + validator, unit tests | `pytest` green; valid `submission.json` for the 240-task placeholder |
| by Oct 19 | M1b: first Kaggle notebook submission (trivial baseline) | Kaggle shows a score (≈ 0 % expected) |
| by Oct 20 | M2: evaluation harness | identity baseline measured on training + evaluation, logged |
| Oct 20–24 | M3: Track A — own DSL solver, one component at a time | each component's Δ score measured and logged |
| Oct 20–26 | M4: Track B — reproduce best usable public notebook on Kaggle | our fork's LB score ≈ the notebook's published score |
| Oct 27–31 | M5: combine with explicit selection rules; runtime + offline checks | combined score ≥ best single approach |
| Nov 1–2 | M6: final submission + documentation | submitted with margin before 23:59 UTC Nov 2 |

## 6. Environment (this laptop)

- Windows 11, RTX 3050 Laptop 6 GB (driver 591.80, CUDA 13.1), 16 GB RAM.
- Python 3.12 and 3.14 installed; `uv` and `git` available; no Kaggle CLI.
- Note: the default `python` on PATH is another project's venv (`manimations\.venv`, Python 3.14) —
  this project needs its own environment.
- The workspace is inside OneDrive (syncing `.venv`, `.git` and model files can cause slowdowns/conflicts).

## 7. Sources

- S1 ARC Prize 2026 overview — https://arcprize.org/competitions/2026
- S2 ARC-AGI-2 track page — https://arcprize.org/competitions/2026/arc-agi-2
- S3 Copy of the Kaggle overview/evaluation/timeline text — https://github.com/johnsonhk88/kaggle-ARC-Prize-2026-ARC-AGI-2
  (official page: https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/overview — needs a browser)
- S4 ARC-AGI-2 paper (Chollet et al., 2025) — https://arxiv.org/abs/2505.11831
- S5 ARC Prize 2025 Technical Report — https://arxiv.org/abs/2601.10904
- S6 ARC Prize 2025 results & analysis — https://arcprize.org/blog/arc-prize-2025-results-analysis
- S7 NVIDIA blog on NVARC — https://developer.nvidia.com/blog/nvidia-kaggle-grandmasters-win-artificial-general-intelligence-competition/
- S8 Leaderboard tracker — https://arc.markbarney.net/arc-leaderboards
- Kaggle leaderboard — https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/leaderboard
