"""Stand-in for E3's NVARC backend (no torch, no GPU), used by tests/test_e3_probe.py.

It stubs `transformers` so NVARC's real arc_loader.py imports, tokenizes with NVARC's token ids (digits 0-9, newline
10, <|im_end|> 15, user 11, assistant 12), skips TTT, and fakes the model: at every reply cell it puts probability
`p_true` on the colour the "model" believes, defined on the ORIGINAL grid and carried into each scoring view with
NVARC's own ArcDataset.forward_mod - so a wrong inverse mapping in the probe puts beliefs on the wrong cells and the
tests fail. Per-output beliefs come from E3_MOCK_CONFIG:
  {"task_i": {"p_true": 0.9, "weak": [[row, col, p]], "prefers": [[row, col, colour, p]]}}
"""
import json
import os
import re
import sys
import types

import numpy as np


def install_transformers_stub():
    if "transformers" not in sys.modules:
        stub = types.ModuleType("transformers")
        stub.AutoTokenizer = object
        sys.modules["transformers"] = stub


class Tokenizer:
    PATTERN = re.compile(r"<\|im_start\|>user|<\|im_start\|>assistant|<\|im_end\|>|\n|[0-9]")
    IDS = {"<|im_start|>user": 11, "<|im_start|>assistant": 12, "<|im_end|>": 15, "\n": 10}

    def encode(self, text):
        return [self.IDS[token] if token in self.IDS else int(token) for token in self.PATTERN.findall(text)]


class Backend:
    def __init__(self, rank, nvarc_dir):
        install_transformers_stub()
        if nvarc_dir not in sys.path:
            sys.path.insert(0, nvarc_dir)
        from arc_loader import ArcDataset, QwenFormatter
        self.ArcDataset = ArcDataset
        self.tokenizer = Tokenizer()
        self.formatter = QwenFormatter(tokenizer=self.tokenizer)
        self.max_seq_length = 8192
        self.max_new_tokens = self.formatter.max_new_tokens()
        self.versions = {"mock": True, "rank": rank}
        with open(os.path.join(os.environ["E3_DATA_DIR"], "arc-agi_evaluation_solutions.json")) as handle:
            self.solutions = json.load(handle)
        self.config = json.loads(os.environ.get("E3_MOCK_CONFIG") or "{}")
        self.trained, self.passes = [], 0

    def train(self, puzzle_ds):
        self.trained.append(list(puzzle_ds.keys))
        return {"global_step": 128, "training_loss": 0.0, "train_runtime": 0.0}

    def forward(self, items):
        self.passes += len(items)
        return [(self.tokenizer.encode(reply), self.logp(view, reply)) for view, _, reply in items]

    def logp(self, view, reply):
        key = view.split(".")[0]
        task, index = key.split("_")
        truth = np.asarray(self.solutions[task][int(index)])
        config = self.config.get(key, {})
        believed = truth.copy()
        confidence = np.full(truth.shape, float(config.get("p_true", 0.9)))
        for row, column, p in config.get("weak", []):
            confidence[row, column] = p
        for row, column, colour, p in config.get("prefers", []):
            believed[row, column] = colour
            confidence[row, column] = p
        view_believed = self.ArcDataset.forward_mod(believed, view)                       # geometry + colours
        view_confidence = self.ArcDataset.forward_mod(confidence, view, use_perm=False)   # geometry only
        ids = self.tokenizer.encode(reply)
        logp = np.full((len(ids), 16), np.log(1e-6))
        height, width = view_believed.shape
        for position in range(len(ids)):
            row, column = divmod(position, width + 1)
            if row < height and column < width:
                p = view_confidence[row, column]
                logp[position, :10] = np.log((1 - p) / 9)
                logp[position, int(view_believed[row, column])] = np.log(p)
            elif position == len(ids) - 1:
                logp[position, 15] = np.log(0.999)
            else:
                logp[position, 10] = np.log(0.999)
        return logp
