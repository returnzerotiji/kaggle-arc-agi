"""Write kernels/nvarc-2026-early-stop/: the submission notebook (kernels/nvarc-baseline-2026, commit 9fdd31e) with one
change, the early stop measured on 2026-10-19 (analysis/2026-10-19/nvarc_levers.py: 0 solved outputs lost on two public
eval runs, ~0.57 h less on a hidden run).

Rule: after the untransposed views of every test output (decode batches 1-2 of each output, 8 views), if every output's
kgmon-best grid holds >= 50 % of that output's (view, beam) votes, the task's transposed views are skipped. If the check
itself fails, the task decodes all views as before. Nothing else changes: same cells, same metadata; the source notebook
is only read. tests/test_nvarc_early_stop.py checks the result.
"""
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SOURCE_DIR = os.path.join(ROOT, "kernels", "nvarc-baseline-2026")
TARGET_DIR = os.path.join(ROOT, "kernels", "nvarc-2026-early-stop")
SOURCE = os.path.join(SOURCE_DIR, "nvarc-baseline-2026.ipynb")
TARGET = os.path.join(TARGET_DIR, "nvarc-2026-early-stop.ipynb")
KERNEL_ID = "abijit111/nvarc-2026-early-stop"

FUNCTION_ANCHOR = "def resolve_nvarc_model_dir():\n"
FUNCTION = '''EARLY_STOP_SHARE = 0.5  # skip a task's 8 transposed views when every output's 8-view vote is at least this clear


def vote_shares(vote_counts, known_scores, output_keys):
    """Per test output: share of its (view, beam) votes held by its kgmon-best grid so far (0.0 without candidates)."""
    shares = []
    for bk in output_keys:
        votes = vote_counts.get(bk, {})
        total = sum(votes.values())
        if total == 0:
            shares.append(0.0)
            continue
        best = max(votes, key=lambda grid_id: votes[grid_id] - np.mean(known_scores[grid_id]))
        shares.append(votes[best] / total)
    return shares


'''
LOOP_ANCHOR = """            known_scores = {}

            for subkeys in batches:

"""
LOOP = """            known_scores = {}
            vote_counts = defaultdict(lambda: defaultdict(int))
            untransposed_batches = 2 * len(test_id_to_subkeys)
            output_keys = [f"{key}_{test_id}" for test_id in test_id_to_subkeys]

            for batch_index, subkeys in enumerate(batches):

                if batch_index == untransposed_batches:
                    try:
                        shares = vote_shares(vote_counts, known_scores, output_keys)
                        stop = min(shares) >= EARLY_STOP_SHARE
                    except Exception as error:
                        print(f"[Rank {rank}] early-stop check failed for puzzle {key}: {error!r}; decoding all views")
                        stop = False
                    if stop:
                        print(f"[Rank {rank}] early stop for puzzle {key}: 8-view vote shares {[round(s, 3) for s in shares]}")
                        break

"""
VOTE_ANCHOR = """                        decoded_result.append({
                            "beam_score": beam_score,
                            "score_aug": augmented_scores,
                            "solution": solution,
                        })
"""
VOTE = VOTE_ANCHOR + """                        vote_counts[bk][grid_id] += 1
"""
PATCHES = [(FUNCTION_ANCHOR, FUNCTION + FUNCTION_ANCHOR), (LOOP_ANCHOR, LOOP), (VOTE_ANCHOR, VOTE)]


def patch_solver(source):
    assert source.startswith("%%writefile arc_solver.py\n")
    for old, new in PATCHES:
        assert source.count(old) == 1, old[:60]
        source = source.replace(old, new)
    return source


def build():
    with open(SOURCE, encoding="utf-8") as handle:
        notebook = json.load(handle)
    solver = [c for c in notebook["cells"] if "".join(c["source"]).startswith("%%writefile arc_solver.py\n")]
    assert len(solver) == 1
    solver[0]["source"] = patch_solver("".join(solver[0]["source"])).splitlines(keepends=True)
    with open(os.path.join(SOURCE_DIR, "kernel-metadata.json"), encoding="utf-8") as handle:
        metadata = json.load(handle)
    metadata.update({"id": KERNEL_ID, "title": KERNEL_ID.split("/")[1], "code_file": os.path.basename(TARGET)})
    return notebook, metadata


if __name__ == "__main__":
    notebook, metadata = build()
    os.makedirs(TARGET_DIR, exist_ok=True)
    with open(TARGET, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(notebook, handle, indent=1, ensure_ascii=False)
        handle.write("\n")
    with open(os.path.join(TARGET_DIR, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")
    print(f"wrote {TARGET}")
