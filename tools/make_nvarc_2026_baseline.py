"""Build our unchanged NVARC baseline for 2026 from the original author's notebook.

Usage:
    python tools/make_nvarc_2026_baseline.py <sorokin_pulled_dir> <reference_code.py> <output_dir> <username> <slug>

The ONLY changes to the original NVARC notebook (sorokin/arc2-qwen3-unsloth-flash-lora-batch4-queue):
  * data path  /kaggle/input/arc-prize-2025/  ->  /kaggle/input/competitions/arc-prize-2026-arc-agi-2/
  * metadata   competition_sources arc-prize-2025 -> arc-prize-2026-arc-agi-2, new private id/title.
Everything else (code, model, kernel source, docker image, machine shape) is kept.
The script stops unless the resulting code cells equal the 33.89-scoring "Failed in AIMO" V1 reference.
"""
import json
import os
import re
import sys

OLD_PATH = "/kaggle/input/arc-prize-2025/"
NEW_PATH = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/"


def normalise(text):
    lines = []
    for line in text.strip().splitlines():
        lines.append(line.rstrip())
    return "\n".join(lines)


def reference_cells(reference_path):
    text = open(reference_path, encoding="utf-8").read()
    parts = re.split(r"\n# ======================= CELL \d+ =======================\n", text)
    cells = []
    for part in parts:
        if part.strip():
            cells.append(normalise(part))
    return cells


def main():
    pulled_dir, reference_path, output_dir, username, slug = sys.argv[1:6]
    notebook_name = [name for name in os.listdir(pulled_dir) if name.endswith(".ipynb")][0]
    notebook = json.load(open(os.path.join(pulled_dir, notebook_name), encoding="utf-8"))
    metadata = json.load(open(os.path.join(pulled_dir, "kernel-metadata.json"), encoding="utf-8"))

    replacements = 0
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        replacements += source.count(OLD_PATH)
        cell["source"] = source.replace(OLD_PATH, NEW_PATH).splitlines(keepends=True)
        cell["outputs"] = []
        cell["execution_count"] = None
    print(f"data-path replacements: {replacements}")

    built = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            text = "".join(cell["source"])
            if text.strip():
                built.append(normalise(text))
    expected = reference_cells(reference_path)
    if built != expected:
        raise SystemExit("ERROR: built notebook differs from the Failed-in-AIMO V1 reference")
    print(f"OK: {len(built)} non-empty code cells identical to the 33.89 reference")

    metadata.pop("id_no", None)
    metadata["id"] = f"{username}/{slug}"
    metadata["title"] = slug
    metadata["code_file"] = f"{slug}.ipynb"
    metadata["is_private"] = True
    metadata["enable_internet"] = False
    metadata["competition_sources"] = ["arc-prize-2026-arc-agi-2"]
    metadata["docker_image_pinning_type"] = "original"
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, metadata["code_file"]), "w", encoding="utf-8") as handle:
        json.dump(notebook, handle, indent=1)
    with open(os.path.join(output_dir, "kernel-metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
