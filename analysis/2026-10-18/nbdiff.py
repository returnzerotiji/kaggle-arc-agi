import json, sys, difflib
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
def cells(p):
    nb = json.load(open(p, encoding="utf-8"))
    out = []
    for c in nb["cells"]:
        s = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        out.append((c["cell_type"], s))
    return out
a, b = cells(sys.argv[1]), cells(sys.argv[2])
print("MARKDOWN in B:")
for t, s in b:
    if t == "markdown": print("  |", s[:1500].replace("\n", "\n  | "))
ta = "\n".join(s for t, s in a if t == "code").splitlines()
tb = "\n".join(s for t, s in b if t == "code").splitlines()
for line in difflib.unified_diff(ta, tb, "baseline", "other", n=1, lineterm=""):
    print(line)
