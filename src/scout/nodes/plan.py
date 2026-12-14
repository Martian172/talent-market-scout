"""plan: draft the search (title variants and area); numbers come from config."""

from __future__ import annotations

from scout import llm_calls
from scout.llm import describe_error
from scout.state import ScoutState
from scout.tools.adzuna import SUPPORTED_COUNTRIES


def plan(state: ScoutState) -> dict:
    """Ask the LLM for title variants and the search area; fall back to the role and
    location as given. Without a supported country there is nothing to search."""
    request = state["request"]
    if request.country_code not in SUPPORTED_COUNTRIES:
        return {
            "search_stopped": "unsupported_country",
            "errors": [
                f"plan: no search planned: country {request.country_code!r} has no Adzuna job data."
            ],
        }
    try:
        search_plan = llm_calls.make_plan(request)
    except Exception as exc:
        search_plan = llm_calls.plan_from(request, [request.role or ""], request.location)
        return {
            "search_plan": search_plan,
            "errors": [
                f"plan: the LLM could not draft a plan ({describe_error(exc)}); "
                "searching the role and location as given."
            ],
        }
    return {"search_plan": search_plan}
