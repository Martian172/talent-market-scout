"""broaden: widen the search one step at a time when too few postings were found.

Retry 1 keeps the place but casts a wider net in time and titles: broader title
variants and 60 days instead of 30. Retry 2 widens the place (city -> state, state ->
whole country) and drops the seniority filter. Every change is logged, so the brief can
say exactly how far the search had to stretch.
"""

from __future__ import annotations

from langchain_core.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from scout import llm_calls
from scout.config import BROADEN_MAX_DAYS_OLD
from scout.llm import describe_error
from scout.schemas import SearchPlan
from scout.state import ScoutState
from scout.tools.adzuna import US_STATES

MAX_TITLE_VARIANTS = 6  # SearchPlan's limit; more titles would use the call budget fast.
SENIORITY_WORDS = {
    "intern",
    "junior",
    "jr",
    "mid",
    "senior",
    "sr",
    "lead",
    "principal",
    "staff",
    "head",
    "chief",
    "executive",
    "trainee",
    "entry",
    "level",
}

# City -> the region Adzuna also understands as a location. Unknown cities widen
# straight to the whole country, which is always valid.
CITY_REGION: dict[str, str] = {
    "austin": "Texas",
    "dallas": "Texas",
    "houston": "Texas",
    "san antonio": "Texas",
    "seattle": "Washington",
    "san francisco": "California",
    "los angeles": "California",
    "san diego": "California",
    "new york": "New York",
    "nyc": "New York",
    "boston": "Massachusetts",
    "chicago": "Illinois",
    "atlanta": "Georgia",
    "denver": "Colorado",
    "miami": "Florida",
    "bangalore": "Karnataka",
    "bengaluru": "Karnataka",
    "mumbai": "Maharashtra",
    "pune": "Maharashtra",
    "hyderabad": "Telangana",
    "chennai": "Tamil Nadu",
    "gurgaon": "Haryana",
    "gurugram": "Haryana",
    "noida": "Uttar Pradesh",
    "kolkata": "West Bengal",
    "ahmedabad": "Gujarat",
    "jaipur": "Rajasthan",
    "kochi": "Kerala",
    "sydney": "New South Wales",
    "melbourne": "Victoria",
    "toronto": "Ontario",
    "vancouver": "British Columbia",
}
_REGIONS = {region.casefold() for region in CITY_REGION.values()} | set(US_STATES)


def wider_location(where: str | None) -> str | None:
    """One step wider: "Austin, Texas" -> "Texas", "Austin" -> "Texas", a state or an
    unknown city -> None (the whole country)."""
    if not where or not where.strip():
        return None
    parts = [part.strip() for part in where.split(",") if part.strip()]
    if len(parts) > 1:
        return ", ".join(parts[1:])
    place = parts[0].casefold()
    if place in _REGIONS:
        return None
    return CITY_REGION.get(place)


def without_seniority(title: str) -> str:
    """ "senior data analyst" -> "data analyst"."""
    words = [w for w in title.split() if w.casefold().strip(".") not in SENIORITY_WORDS]
    return " ".join(words) or title


def _unique(titles: list[str]) -> list[str]:
    return list(dict.fromkeys(t.strip().lower() for t in titles if t and t.strip()))


def broaden(state: ScoutState) -> dict:
    """Widen the plan by one step and start a fresh tool conversation for the next round."""
    plan: SearchPlan = state["search_plan"]
    attempt = state.get("fetch_attempt", 0) + 1
    updates: dict = {"broaden_level": min(attempt, 2)}
    changes: list[str] = []
    errors: list[str] = []

    if attempt == 1:
        try:
            extra = llm_calls.broader_titles(state["request"], plan.title_variants)
        except Exception as exc:
            extra = []
            errors.append(
                f"broaden: the LLM could not suggest broader titles ({describe_error(exc)})."
            )
        titles = _unique(plan.title_variants + extra)[:MAX_TITLE_VARIANTS]
        added = titles[len(plan.title_variants) :]
        if added:
            updates["title_variants"] = titles
            changes.append(f"Retry 1: added the title variants {', '.join(added)}.")
        if plan.max_days_old < BROADEN_MAX_DAYS_OLD:
            updates["max_days_old"] = BROADEN_MAX_DAYS_OLD
            changes.append(
                f"Retry 1: widened the date range from {plan.max_days_old} to "
                f"{BROADEN_MAX_DAYS_OLD} days."
            )
    else:
        wider = wider_location(plan.where)
        if wider != plan.where:
            updates["where"] = wider
            changes.append(
                f"Retry {attempt}: widened the location from {plan.where or 'the whole country'}"
                f" to {wider or 'the whole country'}."
            )
        titles = _unique([without_seniority(t) for t in plan.title_variants])
        if plan.seniority or titles != plan.title_variants:
            updates["seniority"] = None
            updates["title_variants"] = titles[:MAX_TITLE_VARIANTS]
            changes.append(f"Retry {attempt}: dropped the seniority filter.")
        if not changes:
            changes.append(f"Retry {attempt}: nothing left to widen; searched again as before.")

    return {
        "search_plan": SearchPlan.model_validate({**plan.model_dump(), **updates}),
        "fetch_attempt": attempt,
        "assumptions": changes,
        "errors": errors,
        # A new round is a new conversation: old tool results would confuse the model.
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
    }
