"""Read-only scan: list public notebooks of the competition and their output file names (no downloads)."""
import json, re, sys, time
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsRequest, ApiListKernelSessionOutputRequest
from kagglesdk.kernels.types.kernels_enums import KernelsListSortType

COMP = "arc-prize-2026-arc-agi-2"
out_path = sys.argv[1]
max_pages = int(sys.argv[2]) if len(sys.argv) > 2 else 5
api = KaggleApi(); api.authenticate()
kernels = {}
with api.build_kaggle_client() as client:
    for sort in (KernelsListSortType.SCORE_DESCENDING, KernelsListSortType.VOTE_COUNT):
        for page in range(1, max_pages + 1):
            req = ApiListKernelsRequest(); req.competition = COMP; req.sort_by = sort; req.page = page; req.page_size = 100
            resp = client.kernels.kernels_api_client.list_kernels(req)
            items = resp.kernels or []
            for k in items:
                kernels.setdefault(k.ref, {"ref": k.ref, "title": k.title, "votes": k.total_votes, "last_run": str(k.last_run_time),
                                           "models": k.model_data_sources, "datasets": k.dataset_data_sources, "kernels": k.kernel_data_sources,
                                           "machine": k.machine_shape, "rank_" + sort.name: None})
                kernels[k.ref].setdefault("order", {})[sort.name] = (page - 1) * 100 + items.index(k) + 1
            if len(items) < 100:
                break
    print("kernels:", len(kernels), file=sys.stderr)
    interesting = re.compile(r"(candidate|inference_output|harvest|decoded|\.pkl|\.pickle|\.bz2|\.tar|\.tgz|\.npz|\.npy|\.parquet|\.zip)", re.I)
    for i, (ref, info) in enumerate(kernels.items()):
        user, slug = ref.split("/")[-2:]
        req = ApiListKernelSessionOutputRequest(); req.user_name = user; req.kernel_slug = slug; req.page_size = 200
        try:
            resp = client.kernels.kernels_api_client.list_kernel_session_output(req)
            names = [f.file_name for f in (resp.files or [])]
            info["outputs"] = names
            info["log_len"] = len(resp.log or "")
            info["interesting"] = [n for n in names if interesting.search(n) and "unsloth_compiled_cache" not in n and "__pycache__" not in n]
        except Exception as e:
            info["error"] = str(e)[:200]
        if i % 25 == 0:
            print(i, file=sys.stderr)
        time.sleep(0.3)
json.dump(kernels, open(out_path, "w", encoding="utf-8"), indent=1, default=str)
for ref, info in kernels.items():
    if info.get("interesting"):
        print(ref, "|", info["title"][:50], "|", info["interesting"][:8])
