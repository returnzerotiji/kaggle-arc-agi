"""Read-only: full paginated output-file listing for given kernels; summarise eval-task coverage."""
import json, re, sys, time
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

refs = sys.argv[2:]
ev = json.load(open("data/arc-prize-2026/arc-agi_evaluation_challenges.json"))
tr = set(json.load(open("data/arc-prize-2026/arc-agi_training_challenges.json")))
pat = re.compile(r"(?:^|/)([0-9a-f]{8})_(\d+)\.")
api = KaggleApi(); api.authenticate()
result = {}
with api.build_kaggle_client() as client:
    for ref in refs:
        user, slug = ref.split("/")
        names, token, log = [], None, ""
        for _ in range(200):
            req = ApiListKernelSessionOutputRequest(); req.user_name = user; req.kernel_slug = slug; req.page_size = 200
            if token: req.page_token = token
            for attempt in range(8):
                try:
                    resp = client.kernels.kernels_api_client.list_kernel_session_output(req)
                    break
                except Exception as e:
                    if "429" not in str(e): raise
                    time.sleep(20 * (attempt + 1))
            names += [f.file_name for f in (resp.files or [])]
            log = log or (resp.log or "")
            token = resp.next_page_token
            if not token: break
            time.sleep(2)
        keys = {m.group(1) + "_" + m.group(2) for n in names for m in [pat.search(n)] if m}
        ev_keys = {k for k in keys if k[:8] in ev}
        tr_keys = {k for k in keys if k[:8] in tr}
        result[ref] = {"n_files": len(names), "ev_tasks": len({k[:8] for k in ev_keys}), "ev_keys": len(ev_keys),
                       "tr_keys": len(tr_keys), "other": [n for n in names if not pat.search(n)][:30], "log_chars": len(log)}
        print(ref, json.dumps(result[ref])[:900])
        open(sys.argv[1] + "." + slug + ".log.txt", "w", encoding="utf-8").write(log)
json.dump(result, open(sys.argv[1], "w"), indent=1)
