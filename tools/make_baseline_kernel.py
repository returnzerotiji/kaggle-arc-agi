"""Create an UNCHANGED private copy of a pulled Kaggle notebook, ready for `kaggle kernels push`.

Usage:
    python tools/make_baseline_kernel.py <pulled_dir> <output_dir> <kaggle_username> <slug>

Keeps every code cell byte-identical, clears stored outputs, and copies all run settings
from the original metadata (model/competition/dataset sources, GPU, machine shape,
internet off, docker image) with the docker image pinned to the ORIGINAL environment.
Exits with an error if any code cell differs after writing.
"""
import json
import os
import sys


def find_single_notebook(folder):
    notebooks = []
    for name in os.listdir(folder):
        if name.endswith(".ipynb"):
            notebooks.append(name)
    if len(notebooks) != 1:
        raise SystemExit(f"expected one .ipynb in {folder}, found {notebooks}")
    return os.path.join(folder, notebooks[0])


def code_sources(notebook):
    sources = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = cell["source"]
            sources.append("".join(source) if isinstance(source, list) else source)
    return sources


def clear_outputs(notebook):
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None


def build_metadata(original, username, slug, code_file):
    metadata = dict(original)
    metadata.pop("id_no", None)
    metadata["id"] = f"{username}/{slug}"
    metadata["title"] = slug
    metadata["code_file"] = code_file
    metadata["is_private"] = True
    metadata["enable_internet"] = False
    if metadata.get("docker_image"):
        metadata["docker_image_pinning_type"] = "original"
    return metadata


def main():
    pulled_dir, output_dir, username, slug = sys.argv[1:5]
    notebook_path = find_single_notebook(pulled_dir)
    with open(notebook_path, encoding="utf-8") as handle:
        notebook = json.load(handle)
    with open(os.path.join(pulled_dir, "kernel-metadata.json"), encoding="utf-8") as handle:
        original_metadata = json.load(handle)
    original_sources = code_sources(notebook)

    clear_outputs(notebook)
    os.makedirs(output_dir, exist_ok=True)
    code_file = f"{slug}.ipynb"
    output_notebook_path = os.path.join(output_dir, code_file)
    with open(output_notebook_path, "w", encoding="utf-8") as handle:
        json.dump(notebook, handle, indent=1)
    metadata = build_metadata(original_metadata, username, slug, code_file)
    with open(os.path.join(output_dir, "kernel-metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    with open(output_notebook_path, encoding="utf-8") as handle:
        written_sources = code_sources(json.load(handle))
    if written_sources != original_sources:
        raise SystemExit("ERROR: code cells differ from the original")
    print(f"OK: {len(written_sources)} code cells byte-identical to {os.path.basename(notebook_path)}")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
