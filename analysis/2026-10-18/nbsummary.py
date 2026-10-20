import json, sys, re
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
nb = json.load(open(sys.argv[1], encoding="utf-8"))
md, code = [], []
for c in nb["cells"]:
    s = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    (md if c["cell_type"] == "markdown" else code).append(s)
print("--- markdown (first 2500 chars)")
print("\n".join(md)[:2500])
text = "\n".join(code)
print("--- code: %d chars; key lines" % len(text))
pat = re.compile(r"(reasoning_effort|effort|max_tokens|max_new_tokens|max-num-seqs|max_num_seqs|concurren|tensor.parallel|--tp|tp_size|kv.cache|quantiz|temperature|n_samples|attempt|time_budget|deadline|TIME_LIMIT|budget|sglang|vllm serve|speculative|mtp|gpu.memory|context.length|max.model.len|LB|score)", re.I)
seen = 0
for line in text.splitlines():
    if pat.search(line) and len(line.strip()) < 220:
        print("   ", line.strip()); seen += 1
        if seen > 45: break
