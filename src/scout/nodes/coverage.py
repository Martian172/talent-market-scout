"""coverage: are there enough relevant postings to analyse? The routing on this answer
is route_after_coverage in graph.py, so the decision stays visible in the graph."""

from __future__ import annotations

from scout.config import MAX_BROADEN_RETRIES
from scout.state import ScoutState

STOP_REASONS = {
    "auth": "the jobs API rejected the API keys",
    "config": "the jobs API keys are not set",
    "budget": "the per-run call budget was used up",
    "unsupported_country": "Adzuna has no job data for this country",
}


def search_blocked(state: ScoutState) -> bool:
    """True after an error no broader search can fix: bad key, budget used, no country."""
    return bool(state.get("search_stopped"))


def coverage(state: ScoutState) -> dict:
    """Record whether coverage is enough, and say so plainly when we go on without it."""
    plan = state.get("search_plan")
    relevant = len(state.get("postings") or [])
    if plan is None:
        return {
            "coverage_ok": False,
            "assumptions": ["No search was run, so there are no postings."],
        }
    enough = relevant >= plan.min_relevant
    attempt = state.get("fetch_attempt", 0)
    assumptions: list[str] = []
    if not enough and search_blocked(state):
        why = STOP_REASONS.get(state["search_stopped"], state["search_stopped"])
        assumptions.append(
            f"Stopped searching because {why} (a jobs API error broadening cannot fix); "
            f"continued with {relevant} postings."
        )
    elif not enough and attempt >= MAX_BROADEN_RETRIES:
        assumptions.append(
            f"Continued with {relevant} postings after {attempt} retries "
            f"(fewer than the {plan.min_relevant} wanted); evidence is thin."
        )
    return {"coverage_ok": enough, "assumptions": assumptions}
