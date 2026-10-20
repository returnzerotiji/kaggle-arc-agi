"""Download a public kernel's output files whose names match a regex, in parallel, into an empty folder."""
import os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

ref, pattern, out_dir = sys.argv[1], re.compile(sys.argv[2]), sys.argv[3]
os.makedirs(out_dir, exist_ok=True)
user, slug = ref.split("/")
api = KaggleApi(); api.authenticate()
files, token = [], None
with api.build_kaggle_client() as client:
    while True:
        req = ApiListKernelSessionOutputRequest(); req.user_name = user; req.kernel_slug = slug; req.page_size = 200
        if token: req.page_token = token
        for attempt in range(8):
            try:
                resp = client.kernels.kernels_api_client.list_kernel_session_output(req); break
            except Exception as e:
                if "429" not in str(e): raise
                time.sleep(15 * (attempt + 1))
        files += [(f.file_name, f.url) for f in (resp.files or []) if pattern.search(f.file_name)]
        token = resp.next_page_token
        if not token: break
print("matching files:", len(files), "example url host:", files[0][1].split("/")[2] if files else None, flush=True)

def fetch(item):
    name, url = item
    path = os.path.join(out_dir, name.replace("/", os.sep))
    if os.path.exists(path): return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(6):
        r = requests.get(url, timeout=60)
        if r.status_code == 200:
            open(path, "wb").write(r.content); return 1
        time.sleep(5 * (attempt + 1))
    print("FAILED", name, r.status_code, flush=True); return 0

with ThreadPoolExecutor(8) as pool:
    done = sum(pool.map(fetch, files))
print("downloaded:", done, flush=True)
