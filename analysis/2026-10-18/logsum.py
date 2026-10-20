import json, sys, re
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
raw = open(sys.argv[1], encoding="utf-8").read()
try:
    events = json.loads(raw); text = "".join(e.get("data", "") for e in events if isinstance(e, dict))
except Exception:
    text = raw
lines = text.splitlines()
keep = [l.strip()[:200] for l in lines if re.search(r"acc:|subkeys:|Reload score|Unsloth 20\d\d|unsloth OK|Generating submission|stop!", l)]
print("\n".join(keep[:30]))
fin = [float(m.group(1)) for l in lines for m in [re.search(r"finished \w+ in ([\d.]+)s", l)] if m]
print("tasks finished:", len(fin), "mean s/task:", round(sum(fin) / max(1, len(fin)), 1), "timeouts:", sum(1 for l in lines if "timeout after" in l))
