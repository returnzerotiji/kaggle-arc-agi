"""Read-only: GPU quota, submission limits, competition settings for the authenticated user."""
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest
from kagglesdk.competitions.types.competition_api_service import ApiListCompetitionsRequest

COMP = "arc-prize-2026-arc-agi-2"
api = KaggleApi()
api.authenticate()

with api.build_kaggle_client() as client:
    quota = client.kernels.kernels_api_client.get_accelerator_quota_statistics(ApiGetAcceleratorQuotaStatisticsRequest())
    print("quota_refresh_time:", quota.quota_refresh_time)
    for name in ("gpu_quota", "tpu_quota"):
        q = getattr(quota, name)
        if q is None:
            print(name, None)
            continue
        print(name, {k: getattr(q, k) for k in dir(q) if not k.startswith("_") and not callable(getattr(q, k)) and k not in ("endpoint",)})

limits = api.competition_get_submission_limits(COMP)
print("submission limits:", {k: getattr(limits, k) for k in ("num_today", "num_total", "num_allowed_now", "limited_by_total")})

with api.build_kaggle_client() as client:
    request = ApiListCompetitionsRequest()
    request.search = "arc-prize-2026"
    response = client.competitions.competition_api_client.list_competitions(request)
    for c in response.competitions:
        if c.ref.endswith(COMP):
            for k in ("ref", "deadline", "merger_deadline", "new_entrant_deadline", "max_daily_submissions", "max_team_size",
                      "evaluation_metric", "is_kernels_submissions_only", "user_has_entered", "user_rank", "team_count", "reward"):
                print(f"  {k}: {getattr(c, k)}")
