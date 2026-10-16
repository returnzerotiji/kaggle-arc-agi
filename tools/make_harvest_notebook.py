"""Build the "harvest" variant of the NVARC notebook from the original pulled notebook.

Usage:
    python tools/make_harvest_notebook.py <pulled_dir> <output_dir> <kaggle_username> <slug>

<pulled_dir> must contain the original notebook (.ipynb) and kernel-metadata.json,
as produced by:  kaggle kernels pull koushikrudra/failed-in-aimo -p <pulled_dir> -m

What changes (and why):
  1. Commit runs (KAGGLE_IS_COMPETITION_RERUN not set) process ALL 120 evaluation tasks
     instead of 4, giving a full local validation score.
  2. After the submission cell, commit runs archive every decoded candidate
     (/kaggle/inference_outputs) into /kaggle/working so we can download them and
     research candidate re-ranking offline on CPU.
  Competition reruns (hidden test set) execute exactly the original code path.

Every patch must match exactly once; otherwise the script stops with an error.
"""
import json
import os
import sys

ORIGINAL_QUEUE_FILTER = """        if not rerun_mode:
            if key not in ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]:
                continue
"""

ARCHIVE_CELL_SOURCE = """# Harvest: keep every decoded candidate for offline re-ranking research (commit runs only).
import os
import tarfile
if not os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    with tarfile.open("/kaggle/working/inference_outputs.tar.gz", "w:gz") as archive:
        archive.add("/kaggle/inference_outputs", arcname="inference_outputs")
    print("*** archived", len(os.listdir("/kaggle/inference_outputs")), "candidate files")
"""


def find_single_file(folder, extension):
    matches = []
    for name in os.listdir(folder):
        if name.endswith(extension):
            matches.append(name)
    if len(matches) != 1:
        raise SystemExit(f"expected exactly one *{extension} in {folder}, found {matches}")
    return os.path.join(folder, matches[0])


def cell_text(cell):
    source = cell["source"]
    if isinstance(source, list):
        return "".join(source)
    return source


def set_cell_text(cell, text):
    cell["source"] = text.splitlines(keepends=True)


def remove_queue_filter(notebook):
    hits = 0
    for cell in notebook["cells"]:
        text = cell_text(cell)
        if ORIGINAL_QUEUE_FILTER in text:
            set_cell_text(cell, text.replace(ORIGINAL_QUEUE_FILTER, ""))
            hits += 1
    if hits != 1:
        raise SystemExit(f"queue-filter patch matched {hits} cells (expected 1)")


def append_archive_cell(notebook):
    last_index = None
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code" and "data.get_submission(" in cell_text(cell):
            last_index = index
    if last_index is None:
        raise SystemExit("could not find the submission cell")
    new_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": ARCHIVE_CELL_SOURCE.splitlines(keepends=True),
    }
    notebook["cells"].insert(last_index + 1, new_cell)


def clear_outputs(notebook):
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None


def main():
    pulled_dir, output_dir, username, slug = sys.argv[1:5]
    notebook_path = find_single_file(pulled_dir, ".ipynb")
    with open(notebook_path, encoding="utf-8") as handle:
        notebook = json.load(handle)
    with open(os.path.join(pulled_dir, "kernel-metadata.json"), encoding="utf-8") as handle:
        metadata = json.load(handle)

    remove_queue_filter(notebook)
    append_archive_cell(notebook)
    clear_outputs(notebook)

    os.makedirs(output_dir, exist_ok=True)
    code_file = f"{slug}.ipynb"
    with open(os.path.join(output_dir, code_file), "w", encoding="utf-8") as handle:
        json.dump(notebook, handle, indent=1)

    metadata["id"] = f"{username}/{slug}"
    metadata["title"] = slug
    metadata["code_file"] = code_file
    metadata["is_private"] = True
    metadata["enable_internet"] = False
    if metadata.get("docker_image"):
        metadata["docker_image_pinning_type"] = "original"
    metadata.pop("id_no", None)
    with open(os.path.join(output_dir, "kernel-metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"wrote {output_dir}/{code_file}")
    print("metadata:", json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
