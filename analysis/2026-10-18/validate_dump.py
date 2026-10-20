"""Try to load every candidate file with the restricted unpickler; delete files that fail (to be re-fetched)."""
import os, sys
sys.path.insert(0, sys.argv[1])
from rerank_candidates import load_view_file
folder = sys.argv[2]
bad = 0
names = os.listdir(folder)
for name in names:
    try:
        load_view_file(os.path.join(folder, name))
    except Exception as error:
        bad += 1
        print("bad:", name, type(error).__name__, str(error)[:80])
        os.remove(os.path.join(folder, name))
print(f"{folder}: {len(names)} files, {bad} removed")
