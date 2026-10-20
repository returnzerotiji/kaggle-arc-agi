"""E3 - model-probability near-miss repair probe for NVARC (pre-registration: notes/e3_nvarc_repair_probe.md).

Runs inside kernels/e3-repair-probe/e3-repair-probe.ipynb (built by tools/make_e3_notebook.py), which writes NVARC's
arc_loader.py and arc_solver.py byte-identical to the submission notebook, then this file, then runs
`python e3_repair_probe.py` - NVARC's own pattern (Kaggle wraps script kernels in a notebook, and the GPU workers need
a real file to start from).

Per task, on its own GPU worker: NVARC's TTT, unchanged (the setup below is copied from arc_solver.worker and checked
against it by tests/test_e3_probe.py). No DFS decoding. For the task's one hardcoded output the probe scores grids with
NVARC's 8-augmentation NLL and reads per-cell token log-probabilities from the same forward passes:
  near-miss outputs: (1) are the wrong cells among the 8 least-confident cells? (2) does the NLL prefer the truth?
                     (3) does the greedy repair R recover the truth exactly?
  controls:          does R leave the correct grid unchanged? (any change = corruption)
GO only if all five pre-registered criteria hold (GO below). Nothing here is used by the submission.
"""
import gc
import importlib.util
import io
import json
import multiprocessing
import os
import sys
import time
import traceback
import zlib
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

ENV = os.environ.get
START = float(ENV("E3_START") or time.time())        # workers inherit the parent's start (main() sets E3_START)
OUT_DIR = ENV("E3_OUT_DIR", "/kaggle/working")
NVARC_DIR = ENV("E3_NVARC_DIR", os.path.dirname(os.path.abspath(__file__)))   # NVARC's arc_loader.py, arc_solver.py
DATA_DIR = ENV("E3_DATA_DIR", "/kaggle/input/competitions/arc-prize-2026-arc-agi-2")
WORKERS = int(ENV("E3_WORKERS", "4"))                                       # one per L4, as NVARC's starter.py
DEADLINE = START + float(ENV("E3_GLOBAL_MINUTES", "75")) * 60
FINISH_RESERVE = float(ENV("E3_FINISH_RESERVE_SECONDS", "240"))             # no new task this close to the deadline
BACKEND = ENV("E3_BACKEND")                                                 # tests: mock backend file; default NVARC
TARGETS_JSON = ENV("E3_TARGETS_JSON")                                       # tests only: replaces the targets below

LOCALISE_K = 8           # criterion (1): every wrong cell among the 8 least-confident cells
REPAIR_CELLS = 4         # repair R: per round, the 4 least-confident cells, the most probable other colour at each
REPAIR_ROUNDS = 3        # near-misses are 1-3 cells off
SCORE_BATCH = 4          # NVARC's calc_scores is called on 4 augmented sequences at a time
DIGITS, NEWLINE_ID, EOS_ID = 10, 10, 15          # NVARC's ARC_VOCAB: "0".."9" -> 0..9, "Ċ" -> 10, "<|im_end|>" -> 15
GO = {"localised_share": 0.5, "preferred_share": 0.7, "recovered": 4, "controls_changed": 0,
      "seconds_per_output": 25.0}  # pre-registered 2026-10-18 / 2026-10-19, approved by the owner 2026-10-19
# (5) is judged on R's cost in a submission (owner's option B, 2026-10-19, before any E3 run): the start grid's pass
# excluded (NVARC already scores every candidate) and near-misses weighted at their real frequency, not the sample's 50 %
NEAR_MISS_SHARE = 10 / 172     # near-miss outputs per public eval run (9 and 11 of 172)
START_WAIT_SECONDS = 1200      # a worker gives up if the previous one has not imported NVARC by then
MAX_TASK_ERRORS = 2            # a worker stops after this many consecutive whole-task failures (e.g. TTT out of memory)

# Fixed before any E3 run (analysis/2026-10-19/e3_targets.json, from the two public eval runs' dumps; tests compare).
# Near-miss start grid = the truth with these (row, column, wrong colour) cells, i.e. that run's near-miss candidate.
NEAR_MISS = {
    "1ae2feb7_1": [[7, 14, 9]],
    "28a6681f_0": [[8, 3, 0], [8, 4, 0]],
    "2b83f449_0": [[2, 0, 8], [2, 1, 8], [18, 6, 8]],
    "31f7f899_0": [[7, 0, 9], [9, 0, 9]],
    "35ab12c3_0": [[17, 2, 0], [17, 6, 0], [18, 2, 0]],
    "3dc255db_0": [[2, 3, 0], [3, 3, 0]],
    "4a21e3da_1": [[7, 8, 1], [8, 8, 1]],
    "58490d8a_0": [[5, 5, 0], [5, 7, 0], [7, 9, 0]],
    "800d221b_0": [[12, 13, 2]],
    "8e5c0c38_0": [[13, 6, 1], [13, 13, 1]],
    "8f215267_0": [[9, 3, 8], [15, 7, 3]],
    "8f3a5a89_0": [[9, 11, 8], [10, 11, 8], [11, 11, 8]],
    "dd6b8c4b_1": [[0, 4, 7], [0, 6, 7], [10, 0, 9]],
}
# Controls: first 13 single-output tasks both public runs solve at top-1 (by task id); start grid = the truth.
CONTROLS = ["135a2760_0", "1818057f_0", "45a5af55_0", "53fb4810_0", "58f5dbd5_0", "6e453dd6_0", "7666fa5d_0",
            "7b0280bc_0", "7b80bb43_0", "7c66cb00_0", "80a900e0_0", "8b9c3697_0", "981571dc_0"]


def log(message):
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


def load_targets():
    """[(output key, role, wrong cells)] - the hardcoded sets, or a test's replacement."""
    near, controls = NEAR_MISS, CONTROLS
    if TARGETS_JSON:
        with open(TARGETS_JSON) as handle:
            data = json.load(handle)
        near = {key: value["wrong_cells"] for key, value in data["near_miss"].items()}
        controls = data["controls"]
    return [(key, "near_miss", cells) for key, cells in sorted(near.items())] + [(key, "control", []) for key in controls]


# ---------------- pure logic (no torch; tested locally against NVARC's real arc_loader.py) ----------------

def apply_wrong_cells(truth, cells):
    grid = np.array(truth, dtype=int)
    for row, column, colour in cells:
        if grid[row, column] == colour:
            raise ValueError(f"cell ({row}, {column}) already has colour {colour}")
        grid[row, column] = colour
    return grid


def reply_layout(grid):
    """Token ids NVARC's tokenizer gives a reply: one token per cell, a newline between rows, then <|im_end|>."""
    ids = []
    for index, row in enumerate(np.asarray(grid).tolist()):
        ids += [int(value) for value in row]
        if index < len(grid) - 1:
            ids.append(NEWLINE_ID)
    return ids + [EOS_ID]


def cell_positions(shape):
    height, width = shape
    return np.array([[row * (width + 1) + column for column in range(width)] for row in range(height)])


def augmentation_seed(key):
    """NVARC seeds a grid's 8 scoring views with hash(key), which Python randomises per process. E3 fixes the seed per
    output, so the start grid, the truth and every edit of one output are scored on the same 8 views."""
    return zlib.crc32(key.encode()) % 1024 ** 2


def scoring_items(arc_dataset, queries, key, grid, formatter, max_len, seed):
    """NVARC's scoring views for one candidate grid (arc_solver.worker): 2 x 4 rotations with one random colour
    permutation and train order each, train pairs cut to max_len. Returns [(view key, input, reply, view grid)]."""
    dataset = arc_dataset(keys=[key], queries={key: queries}, replies={key: [np.asarray(grid).tolist()]})
    dataset = dataset.augment(seed=seed)
    dataset = dataset.cut_to_len(formatter=formatter, name="input", max_len=max_len)
    return [(view, sample["input"], sample["reply"], np.asarray(dataset.replies[view][0]))
            for view, sample in zip(dataset.keys, dataset.as_list(formatter))]


def score_grid(grid, items_fn, forward, invert):
    """NVARC's 8-view score of a grid (mean NLL of the whole reply, as calc_scores), plus each cell's log-probability
    of every colour, mapped back to the original orientation and colours with NVARC's ArcDataset.invert_mod."""
    items = items_fn(grid)
    outputs = forward([(view, query, reply) for view, query, reply, _ in items])
    nlls, maps = [], []
    for (view, _, _, view_grid), (ids, logp) in zip(items, outputs):
        expected = reply_layout(view_grid)
        if list(ids) != expected:
            raise RuntimeError(f"reply tokens do not follow one token per cell for {view}: {list(ids)[:40]} vs "
                               f"{expected[:40]}")
        logp = np.asarray(logp, dtype=np.float64)
        nlls.append(-float(logp[np.arange(len(ids)), ids].sum()))
        per_cell = logp[cell_positions(view_grid.shape)][..., :DIGITS]
        maps.append(np.asarray(invert(per_cell, view), dtype=np.float64))
    shapes = {m.shape for m in maps}
    if shapes != {np.shape(grid) + (DIGITS,)}:
        raise RuntimeError(f"inverted per-cell maps have shapes {shapes}, grid {np.shape(grid)}")
    return {"nll": float(np.mean(nlls)), "nlls": nlls, "colour_logp": np.mean(maps, axis=0), "passes": len(items)}


def cell_confidence(grid, colour_logp):
    """Mean log-probability, over the 8 views, of each cell's own colour."""
    return np.take_along_axis(colour_logp, np.asarray(grid, dtype=int)[..., None], axis=-1)[..., 0]


def confidence_order(grid, colour_logp):
    """Cells from least to most confident (stable on ties)."""
    confidence = cell_confidence(grid, colour_logp)
    return [tuple(int(x) for x in np.unravel_index(i, confidence.shape))
            for i in np.argsort(confidence, axis=None, kind="stable")]


def colour_order(grid, colour_logp, cell):
    """Colours other than the cell's own, most probable first."""
    row, column = cell
    own = int(np.asarray(grid)[row, column])
    scores = colour_logp[row, column]
    return [int(c) for c in np.argsort(-scores, kind="stable") if int(c) != own]


def repair(grid, score, first=None, cells=REPAIR_CELLS, rounds=REPAIR_ROUNDS):
    """Repair R: per round, change one of the `cells` least-confident cells to its most probable other colour, scoring
    each such edit; keep the best edit only if it lowers the 8-view NLL; stop when none does or after `rounds`."""
    current = np.array(grid, dtype=int)
    state = first if first is not None else score(current)
    passes, trace = state["passes"], []
    for _ in range(rounds):
        edits = []
        for cell in confidence_order(current, state["colour_logp"])[:cells]:
            colour = colour_order(current, state["colour_logp"], cell)[0]
            edited = current.copy()
            edited[cell] = colour
            result = score(edited)
            passes += result["passes"]
            edits.append((result["nll"], cell, colour, result, edited))
        best = min(edits, key=lambda edit: edit[0])
        accepted = best[0] < state["nll"]
        trace.append({"nll_before": state["nll"], "accepted": accepted,
                      "edits": [{"cell": list(cell), "colour": colour, "nll": nll} for nll, cell, colour, _, _ in edits]})
        if not accepted:
            break
        current, state = best[4], best[3]
    return current, {"rounds": trace, "passes": passes}


def probe_output(key, role, truth, start, score):
    """All E3 measurements for one output; `score(grid)` returns score_grid's result."""
    truth, start = np.asarray(truth, dtype=int), np.asarray(start, dtype=int)
    record = {"key": key, "role": role, "shape": list(truth.shape)}
    t0 = time.perf_counter()
    first = score(start)
    t_edits = time.perf_counter()  # a submission already has the start grid's pass from NVARC's own scoring
    record["nll_start"] = first["nll"]
    if role == "near_miss":
        wrong = [tuple(int(x) for x in cell) for cell in np.argwhere(start != truth)]
        order = confidence_order(start, first["colour_logp"])
        rank = {cell: n + 1 for n, cell in enumerate(order)}
        record["wrong_cells"] = [list(cell) for cell in wrong]
        record["wrong_cell_confidence_ranks"] = [rank[cell] for cell in wrong]
        record["truth_colour_ranks"] = [colour_order(start, first["colour_logp"], cell).index(int(truth[cell])) + 1
                                        for cell in wrong]
        record["localised"] = all(rank[cell] <= LOCALISE_K for cell in wrong)
    final, info = repair(start, score, first=first)
    end = time.perf_counter()
    record["repair"] = {"recovered": bool(np.array_equal(final, truth)), "changed": not np.array_equal(final, start),
                        "final_cells_off": int((final != truth).sum()),
                        "seconds": end - t0,                # R incl. the start grid's own 8-view pass
                        "seconds_edits": end - t_edits,     # R in a submission (criterion 5)
                        "passes": info["passes"], "rounds": info["rounds"]}
    if role == "near_miss":
        record["nll_truth"] = score(truth)["nll"]   # after R, so R's time excludes it
        record["preferred"] = record["nll_truth"] < record["nll_start"]
    return record


def verdict(records, targets):
    """The pre-registered decision. Every target must be measured, otherwise INCONCLUSIVE (values still reported,
    with unmeasured outputs counted as failures)."""
    by_key = {r["key"]: r for r in records if "error" not in r}
    near_keys = [k for k, role, _ in targets if role == "near_miss"]
    control_keys = [k for k, role, _ in targets if role == "control"]
    near = [by_key[k] for k in near_keys if k in by_key]
    controls = [by_key[k] for k in control_keys if k in by_key]
    missing = sorted(k for k in near_keys + control_keys if k not in by_key)
    seconds = [r["repair"]["seconds"] for r in near + controls]

    def mean_edits(rows):
        return float(np.mean([r["repair"].get("seconds_edits", r["repair"]["seconds"]) for r in rows])) if rows else None
    values = {"localised_share": sum(r["localised"] for r in near) / max(1, len(near_keys)),
              "preferred_share": sum(r["preferred"] for r in near) / max(1, len(near_keys)),
              "recovered": sum(r["repair"]["recovered"] for r in near),
              "controls_changed": sum(r["repair"]["changed"] for r in controls),
              # reported only: R over the 26 outputs incl. the start pass (the measure first approved)
              "seconds_per_output": float(np.mean(seconds)) if seconds else None,
              "seconds_max": float(np.max(seconds)) if seconds else None,
              # criterion (5): R's cost in a submission - start pass excluded, near-misses at 10 of 172 outputs
              "submission_seconds_per_output": (NEAR_MISS_SHARE * mean_edits(near)
                                                + (1 - NEAR_MISS_SHARE) * mean_edits(controls))
              if near and controls else None}
    criteria = {"1_localised": values["localised_share"] >= GO["localised_share"],
                "2_preferred": values["preferred_share"] >= GO["preferred_share"],
                "3_recovered": values["recovered"] >= GO["recovered"],
                "4_controls_unchanged": values["controls_changed"] <= GO["controls_changed"],
                "5_seconds": values["submission_seconds_per_output"] is not None
                and values["submission_seconds_per_output"] <= GO["seconds_per_output"]}
    if missing:
        decision = "INCONCLUSIVE"
    elif all(criteria.values()):
        decision = "GO"
    elif criteria["1_localised"] and criteria["2_preferred"]:
        decision = "REPORT-NO-BUILD"
    else:
        decision = "NO-GO"
    return {"decision": decision, "criteria": criteria, "values": values, "missing": missing,
            "near_miss_measured": len(near), "controls_measured": len(controls)}


# ---------------- NVARC on the GPU (Kaggle only) ----------------

class NvarcBackend:
    """NVARC's model, LoRA, TTT and scoring forward pass, set up exactly as arc_solver.worker (copied, test-checked)."""

    def __init__(self, rank, out_dir):
        import torch
        torch.set_default_device("cpu")
        wait_for_previous(rank, out_dir)   # NVARC's starter.py: "Fix Unsloth patching issue" - one import at a time
        sys.path.insert(0, NVARC_DIR)
        import arc_solver as nv
        from arc_loader import ArcDataset, QwenFormatter
        with open(os.path.join(out_dir, f".e3_worker{rank}"), "w") as handle:
            handle.write("Ok")
        self.torch, self.nv, self.ArcDataset = torch, nv, ArcDataset

        peft_params = dict(
            r=256,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed_tokens", "lm_head"],
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            use_gradient_checkpointing=False,
            random_state=42,
            use_rslora=True,
            loftq_config=None,
        )
        self.train_args = dict(
            per_device_eval_batch_size=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            num_train_epochs=1,
            warmup_steps=0,
            warmup_ratio=0.1,
            max_grad_norm=1.0,
            learning_rate=5e-5,
            optim="adamw_torch",
            weight_decay=0.0,
            lr_scheduler_type="cosine",
            seed=42,
            report_to="none",
            save_strategy="no",
            eval_strategy="no",
            logging_strategy="no",
            fp16=False,
            bf16=True,
            # Disable FSDP (use standard DDP)
            fsdp="",
            ddp_find_unused_parameters=False,
            dataloader_num_workers=0,
            gradient_checkpointing=False,
        )
        self.max_seq_length = 8192
        model, tokenizer = nv.FastLanguageModel.from_pretrained(
            model_name=nv.resolve_nvarc_model_dir(),
            full_finetuning=False,
            load_in_4bit=False,
            local_files_only=True,
            use_gradient_checkpointing=False,
            max_seq_length=self.max_seq_length,
        )
        model = nv.FastLanguageModel.get_peft_model(model, **peft_params)
        for name, param in model.named_parameters():
            if param.dtype == torch.float32:
                param.data = param.data.to(torch.bfloat16)
        default_weights = nv.get_peft_model_state_dict(model, adapter_name="default")
        self.default_weights = {k: v.clone().detach() for k, v in default_weights.items()}
        self.collator = nv.QwenDataCollatorForCompletionOnlyLM(tokenizer=tokenizer, mlm=False)
        self.formatter = QwenFormatter(tokenizer=tokenizer)
        self.model, self.tokenizer = model, tokenizer
        self.max_new_tokens = self.formatter.max_new_tokens()
        probe = [[1, 2, 3], [4, 5, 6]]
        if tokenizer.encode(self.formatter.fmt_reply([probe])) != reply_layout(probe):
            raise RuntimeError(f"tokenizer layout check failed: {tokenizer.encode(self.formatter.fmt_reply([probe]))}")
        import peft
        import transformers
        import unsloth
        self.versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                         "peft": peft.__version__, "unsloth": getattr(unsloth, "__version__", None),
                         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}

    def train(self, puzzle_ds):
        """NVARC's per-task TTT (arc_solver.worker, lines between 'load_result = ...' and 'for_inference')."""
        nv, torch, model, formatter = self.nv, self.torch, self.model, self.formatter
        max_seq_length = self.max_seq_length
        load_result = nv.set_peft_model_state_dict(
            model,
            self.default_weights.copy(),
            adapter_name="default",
        )
        model = nv.FastLanguageModel.for_training(model)
        train_ds = puzzle_ds.augment(n=16, shfl_keys=True, seed=1)
        train_ds = train_ds.cut_to_len(formatter=formatter, name="text", max_len=max_seq_length)
        with io.StringIO() as buf, redirect_stdout(buf), redirect_stderr(buf):
            trainer = nv.UnslothFixedTrainer(
                model=model,
                tokenizer=self.tokenizer,
                data_collator=self.collator,
                train_dataset=nv.Dataset.from_list(train_ds.as_list(formatter)),
                dataset_text_field="text",
                max_seq_length=max_seq_length,
                args=nv.UnslothTrainingArguments(**self.train_args),
            )
            stats = trainer.train()
            model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
            del trainer
        model = nv.FastLanguageModel.for_inference(model)
        gc.collect()
        torch.cuda.empty_cache()
        self.model = model
        return {"global_step": stats.global_step, "training_loss": stats.training_loss,
                "train_runtime": stats.metrics.get("train_runtime")}

    def forward(self, items):
        """NVARC's calc_scores forward pass (query + reply, PAD-padded, batches of 4), keeping per-token
        log-probabilities of the reply; items = [(view key, query text, reply text)]."""
        torch, nv = self.torch, self.nv
        results = []
        with torch.inference_mode():
            for begin in range(0, len(items), SCORE_BATCH):
                chunk = items[begin:begin + SCORE_BATCH]
                queries = [self.tokenizer.encode(query) for _, query, _ in chunk]
                answers = [self.tokenizer.encode(reply) for _, _, reply in chunk]
                tokens = [q + a for q, a in zip(queries, answers)]
                width = max(len(t) for t in tokens)
                input_ids = torch.tensor([t + [nv.PAD_ID] * (width - len(t)) for t in tokens],
                                         device=self.model.device, dtype=torch.long)
                outputs = self.model(input_ids=input_ids, return_dict=True, use_cache=True)
                logits = outputs.logits.float().cpu().log_softmax(-1)
                for row, query_ids, answer_ids in zip(logits, queries, answers):
                    n = len(query_ids)
                    results.append((answer_ids, row[n - 1:n - 1 + len(answer_ids), :16].numpy()))
        return results


def wait_for_previous(rank, out_dir, timeout=None, poll=5.0):
    """Wait until worker rank-1 has imported NVARC; fail at once if it failed to start (no idle waiting to the cap)."""
    timeout = START_WAIT_SECONDS if timeout is None else timeout
    began = time.time()
    while rank > 0 and not os.path.exists(os.path.join(out_dir, f".e3_worker{rank - 1}")):
        if os.path.exists(os.path.join(out_dir, f"e3_worker{rank - 1}_error.json")):
            raise RuntimeError(f"worker {rank - 1} failed to start")
        if time.time() - began > timeout:
            raise RuntimeError(f"worker {rank - 1} did not import NVARC within {timeout:.0f} s")
        time.sleep(poll)


def make_backend(rank, out_dir):
    if BACKEND:
        spec = importlib.util.spec_from_file_location("e3_backend", BACKEND)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Backend(rank, NVARC_DIR)
    return NvarcBackend(rank, out_dir)


# ---------------- tasks, workers, orchestration ----------------

def find_data():
    import glob
    path = os.path.join(DATA_DIR, "arc-agi_evaluation_challenges.json")
    if not os.path.exists(path):
        found = sorted(glob.glob("/kaggle/input/**/arc-agi_evaluation_challenges.json", recursive=True))
        if not found:
            raise FileNotFoundError("arc-agi_evaluation_challenges.json not found")
        path = found[0]
    with open(path) as handle:
        challenges = json.load(handle)
    with open(path.replace("challenges", "solutions")) as handle:
        solutions = json.load(handle)
    return challenges, solutions


def run_task(task, entries, backend, solutions):
    """NVARC's TTT on one task, then probe_output for its target output(s)."""
    t0 = time.time()
    arc_dataset = backend.ArcDataset
    puzzle_ds = backend.test_set.change_keys([task])
    ttt = backend.train(puzzle_ds)
    ttt_seconds = time.time() - t0
    multi = puzzle_ds.split_multi_replies()
    max_len = backend.max_seq_length - backend.max_new_tokens
    records = []
    for key, role, cells in entries:
        try:
            truth = np.asarray(solutions[task][int(key.split("_")[1])], dtype=int)
            start = truth.copy() if role == "control" else apply_wrong_cells(truth, cells)
            queries, seed = multi.queries[key], augmentation_seed(key)

            def items_fn(grid, key=key, queries=queries, seed=seed):
                return scoring_items(arc_dataset, queries, key, grid, backend.formatter, max_len, seed)

            def score(grid, items_fn=items_fn):
                return score_grid(grid, items_fn, backend.forward, arc_dataset.invert_mod)

            record = probe_output(key, role, truth, start, score)
        except Exception as error:
            record = {"key": key, "role": role, "error": repr(error), "traceback": traceback.format_exc()[-2500:]}
        records.append(record)
        log(f"{key} {role}: " + (record.get("error") or
            f"localised {record.get('localised')} preferred {record.get('preferred')} recovered "
            f"{record['repair']['recovered']} changed {record['repair']['changed']} R {record['repair']['seconds']:.1f}s"))
    return {"task": task, "ttt": ttt, "ttt_seconds": ttt_seconds, "records": records, "seconds": time.time() - t0,
            "versions": getattr(backend, "versions", None)}


def claim(out_dir, task):
    try:
        os.close(os.open(os.path.join(out_dir, "e3_claims", task), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def worker(rank, out_dir):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)       # NVARC's starter.py: one GPU per worker
    try:
        backend = make_backend(rank, out_dir)
        challenges, solutions = find_data()
        backend.test_set = backend.ArcDataset(queries=challenges, is_orig=True)
        with open(os.path.join(out_dir, "e3_queue.json")) as handle:
            queue = json.load(handle)
    except Exception as error:
        with open(os.path.join(out_dir, f"e3_worker{rank}_error.json"), "w") as handle:
            json.dump({"rank": rank, "error": repr(error), "traceback": traceback.format_exc()[-4000:]}, handle)
        log(f"worker {rank} failed to start: {error!r}")
        return
    log(f"worker {rank} ready: {getattr(backend, 'versions', None)}")
    errors_in_row = 0
    for task, entries in queue:
        if not claim(out_dir, task):
            continue
        path = os.path.join(out_dir, "e3_tasks", f"{task}.json")
        if time.time() > DEADLINE - FINISH_RESERVE:
            result = {"task": task, "skipped": "deadline", "records": []}
        else:
            try:
                result = run_task(task, entries, backend, solutions)
                errors_in_row = 0
            except Exception as error:
                errors_in_row += 1
                result = {"task": task, "error": repr(error), "traceback": traceback.format_exc()[-4000:],
                          "records": [{"key": key, "role": role, "error": repr(error)} for key, role, _ in entries]}
        result["rank"] = rank
        with open(path, "w") as handle:
            json.dump(result, handle, default=float)
        log(f"worker {rank}: task {task} done ({result.get('seconds', 0):.0f}s){' ERROR ' + result['error'] if 'error' in result else ''}")
        if errors_in_row >= MAX_TASK_ERRORS:
            with open(os.path.join(out_dir, f"e3_worker{rank}_error.json"), "w") as handle:
                json.dump({"rank": rank, "error": f"stopped after {errors_in_row} consecutive task errors",
                           "last": result.get("error")}, handle)
            log(f"worker {rank} STOPPED after {errors_in_row} consecutive task errors: {result.get('error')}")
            return


def main():
    os.makedirs(os.path.join(OUT_DIR, "e3_tasks"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "e3_claims"), exist_ok=True)
    targets = load_targets()
    challenges, _ = find_data()
    by_task = {}
    for key, role, cells in targets:
        by_task.setdefault(key.split("_")[0], []).append((key, role, cells))

    def size(task):     # longest tasks first (sequence length ~ cells in all pairs)
        pairs = challenges[task]["train"] + challenges[task]["test"]
        return sum(np.size(grid) for pair in pairs for grid in pair.values())

    queue = sorted(by_task.items(), key=lambda item: -size(item[0]))
    with open(os.path.join(OUT_DIR, "e3_queue.json"), "w") as handle:
        json.dump(queue, handle)
    log(f"E3: {len(targets)} outputs in {len(queue)} tasks on {WORKERS} workers; deadline "
        f"{(DEADLINE - START) / 60:.0f} min")
    os.environ["E3_START"] = repr(START)
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=worker, args=(rank, OUT_DIR)) for rank in range(WORKERS)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=max(1.0, DEADLINE + 120 - time.time()))
    for process in processes:
        if process.is_alive():
            process.terminate()
    results = {"config": {"go": GO, "localise_k": LOCALISE_K, "repair_cells": REPAIR_CELLS,
                          "repair_rounds": REPAIR_ROUNDS, "workers": WORKERS, "deadline_minutes": (DEADLINE - START) / 60,
                          "targets": targets}, "tasks": {}, "worker_errors": []}
    records = []
    for task in by_task:
        path = os.path.join(OUT_DIR, "e3_tasks", f"{task}.json")
        if os.path.exists(path):
            with open(path) as handle:
                result = json.load(handle)
            results["tasks"][task] = {k: v for k, v in result.items() if k != "records"}
            records += result.get("records", [])
    for rank in range(WORKERS):
        path = os.path.join(OUT_DIR, f"e3_worker{rank}_error.json")
        if os.path.exists(path):
            with open(path) as handle:
                results["worker_errors"].append(json.load(handle))
    results["records"] = records
    results["summary"] = verdict(records, targets)
    results["seconds"] = time.time() - START
    with open(os.path.join(OUT_DIR, "e3_results.json"), "w") as handle:
        json.dump(results, handle, default=float)
    log(f"E3 summary: {json.dumps(results['summary'])}")


if __name__ == "__main__":
    main()
