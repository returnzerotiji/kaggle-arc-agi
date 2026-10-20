import json, sys
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.competitions.types.competition_api_service import ApiListCompetitionPagesRequest
api = KaggleApi(); api.authenticate()
with api.build_kaggle_client() as client:
    req = ApiListCompetitionPagesRequest()
    for field in ("competition_name", "competition_id"):
        if hasattr(req, field) and field == "competition_name":
            req.competition_name = sys.argv[1]
    resp = client.competitions.competition_api_client.list_competition_pages(req)
    pages = []
    for p in resp.pages or []:
        d = {k: getattr(p, k) for k in dir(p) if not k.startswith("_") and not callable(getattr(p, k)) and k != "endpoint"}
        pages.append({k: (str(v) if not isinstance(v, (str, int, float, bool, type(None))) else v) for k, v in d.items()})
    json.dump(pages, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
    for p in pages:
        print(p.get("name"), "|", len(p.get("content") or ""), "chars")
