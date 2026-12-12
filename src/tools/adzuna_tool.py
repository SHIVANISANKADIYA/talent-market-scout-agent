"""LangChain tool wrapping the Adzuna jobs search API.

Never raises: every failure path (bad input, HTTP error, timeout, connection
error) is returned as a structured {"ok": False, ...} payload so the calling
model can see what went wrong and decide how to adapt, and so the graph
never crashes on a flaky API. Returns a JSON string (not a dict) so it
round-trips cleanly through a ToolMessage's content.
"""

import json
import time

import requests
from langchain.tools import tool

from src.config import ADZUNA_APP_ID, ADZUNA_APP_KEY, SUPPORTED_COUNTRIES

ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs"


@tool
def search_jobs(
    title: str,
    country_code: str,
    where: str | None = None,
    max_days_old: int | None = None,
    results_per_page: int = 50,
    page: int = 1,
    salary_min: int | None = None,
) -> str:
    """Search Adzuna for live job postings.

    Args:
        title: Job title/keywords (Adzuna's `what` param).
        country_code: One of gb,us,at,au,be,br,ca,ch,de,es,fr,in,it,mx,nl,nz,pl,sg,za.
        where: Free-text place name (city/region) to narrow results.
        max_days_old: Only return postings at most this many days old.
        results_per_page: Results per page (use 50; call again with a higher page for more).
        page: 1-indexed page number.
        salary_min: Optional minimum salary filter, in the country's local currency.

    Returns:
        A JSON-encoded string. On success: {"ok": true, "count": int, "results": [raw
        Adzuna job dicts]}. On failure: {"ok": false, "error_type": "bad_request" |
        "not_found" | "auth_error" | "rate_limited" | "server_error" | "timeout" |
        "connection" | "unknown", "message": str, "status_code": int | null}. Never raises.
    """
    if country_code not in SUPPORTED_COUNTRIES:
        return json.dumps(
            {
                "ok": False,
                "error_type": "bad_request",
                "message": f"Unsupported country_code '{country_code}'",
                "status_code": None,
            }
        )

    params = {
        "app_id": ADZUNA_APP_ID,
        "app_key": ADZUNA_APP_KEY,
        "what": title,
        "where": where,
        "max_days_old": max_days_old,
        "results_per_page": results_per_page,
        "salary_min": salary_min,
        "content-type": "application/json",
    }
    params = {k: v for k, v in params.items() if v is not None}
    url = f"{ADZUNA_BASE}/{country_code}/search/{page}"

    last_error: tuple[str, str] = ("unknown", "Unknown error")
    for attempt in range(3):  # 1 try + 2 retries, for transient errors only
        try:
            resp = requests.get(url, params=params, timeout=20)
        except requests.exceptions.Timeout:
            last_error = ("timeout", "Adzuna request timed out")
        except requests.exceptions.ConnectionError as exc:
            last_error = ("connection", str(exc))
        else:
            if resp.status_code == 200:
                data = resp.json()
                return json.dumps({"ok": True, "count": data.get("count", 0), "results": data.get("results", [])})
            if resp.status_code == 410:
                return json.dumps(
                    {
                        "ok": False,
                        "error_type": "auth_error",
                        "message": "Adzuna authorisation failed (check app_id/app_key)",
                        "status_code": 410,
                    }
                )
            if resp.status_code == 400:
                return json.dumps(
                    {"ok": False, "error_type": "bad_request", "message": resp.text[:300], "status_code": 400}
                )
            if resp.status_code == 404:
                return json.dumps(
                    {"ok": False, "error_type": "not_found", "message": resp.text[:300], "status_code": 404}
                )
            if resp.status_code == 429:
                last_error = ("rate_limited", "Adzuna rate limit hit")
            elif resp.status_code >= 500:
                last_error = ("server_error", f"Adzuna server error {resp.status_code}")
            else:
                return json.dumps(
                    {
                        "ok": False,
                        "error_type": "unknown",
                        "message": resp.text[:300],
                        "status_code": resp.status_code,
                    }
                )
        time.sleep(2**attempt)

    return json.dumps({"ok": False, "error_type": last_error[0], "message": last_error[1], "status_code": None})
