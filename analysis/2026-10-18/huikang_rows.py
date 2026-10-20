import re, sys, json
html = open(sys.argv[1], encoding="utf-8").read()
dates = re.findall(r'<th class="date-header">([^<]+)</th>', html)
rows = {}
for tr in re.findall(r"<tr>(.*?)</tr>", html, flags=re.S):
    team = re.search(r'<td class="team-cell">(.*?)</td>', tr)
    if not team: continue
    name = re.sub(r"<[^>]+>", "", team.group(1)).strip()
    cells = re.findall(r'<td class="score-cell[^"]*">(.*?)</td>', tr, flags=re.S)
    seq = []
    for d, c in zip(dates, cells):
        s = re.search(r'score-value">([^<]*)<', c); t = re.search(r'time-value">([^<]*)<', c)
        if t:
            h = re.search(r"(\d+)h", t.group(1)); m = re.search(r"(\d+)m", t.group(1))
            mins = (int(h.group(1)) if h else 0) * 60 + (int(m.group(1)) if m else 0)
            sc = s.group(1) if s else "-"
            seq.append((d, float(sc) if re.fullmatch(r"[0-9.]+", sc) else None, mins))
    rows[name] = seq
json.dump(rows, open(sys.argv[2], "w", encoding="utf-8"))
print("teams parsed:", len(rows))
