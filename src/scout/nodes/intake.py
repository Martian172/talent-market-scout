"""intake: turn the user's words into a HiringRequest and fill gaps we can fill safely."""

from __future__ import annotations

import re

from langgraph.runtime import Runtime

from scout import llm_calls
from scout.llm import describe_error
from scout.schemas import HiringRequest
from scout.state import ScoutState
from scout.tools.adzuna import SUPPORTED_COUNTRIES, country_for_location, currency_for

DEFAULT_USER_ID = "anonymous"
PREFERENCE_FIELDS = ("currency", "country_code", "seniority")  # What the Store remembers.


def rule_parse(text: str) -> HiringRequest:
    """Fallback when the LLM is unavailable: "role, location" split on the first comma."""
    role, _, location = text.partition(",")
    return HiringRequest(role=role.strip() or None, location=location.strip() or None)


# A "location" that is really a work mode: "remote", "anywhere", "work from home".
_REMOTE = re.compile(
    r"\b(?:fully\s+|100%\s+)?(?:remote(?:ly)?|anywhere|work(?:ing)?\s+from\s+home|wfh)\b",
    re.IGNORECASE,
)


def split_remote(request: HiringRequest) -> HiringRequest:
    """Move "remote" out of the location (or role) into work_mode: "Rust developer,
    remote" means remote work in some country, not a place called Remote. What is left
    of the location ("Remote, India" -> "India") is kept."""
    found = False
    updates: dict = {}
    for name in ("location", "role"):
        value = getattr(request, name)
        if value and _REMOTE.search(value):
            found = True
            rest = " ".join(_REMOTE.sub(" ", value).replace("(", " ").replace(")", " ").split())
            updates[name] = rest.strip(" ,-/") or None
    if not found:
        return request
    if not updates.get("role", request.role):
        updates.pop("role", None)  # "Remote" alone is not a role; keep what was there.
    return request.model_copy(update={**updates, "work_mode": "remote"})


def fill_country_and_currency(
    request: HiringRequest,
) -> tuple[HiringRequest, list[str]]:
    """Map the location to a country (our table wins over the LLM, which can guess) and
    default the currency to the country's own. Returns the request and the assumptions."""
    assumptions: list[str] = []
    known = country_for_location(request.location)
    if known and known != request.country_code:
        request = request.model_copy(update={"country_code": known})
    currency = currency_for(request.country_code)
    if request.currency is None and currency:
        request = request.model_copy(update={"currency": currency})
        assumptions.append(
            f"Currency not given; reporting pay in {currency}, the local currency "
            f"for country '{request.country_code}'."
        )
    return request, assumptions


def _apply_preferences(
    request: HiringRequest, preferences: dict
) -> tuple[HiringRequest, list[str]]:
    """Fill only empty fields from saved preferences, logging each one."""
    updates, assumptions = {}, []
    for name in PREFERENCE_FIELDS:
        value = preferences.get(name)
        if name == "country_code" and request.location:
            continue  # The place asked for decides the country, never an old preference.
        if value and getattr(request, name) is None:
            updates[name] = value
            assumptions.append(f"Used your saved preference {name} = {value!r}.")
    if not updates:
        return request, []
    try:  # Validate, so a stale saved value (e.g. a bad currency) cannot slip in.
        return HiringRequest.model_validate({**request.model_dump(), **updates}), assumptions
    except ValueError:
        return request, ["Ignored saved preferences that are no longer valid."]


def filled_fields(before: HiringRequest, after: HiringRequest) -> list[str]:
    """Preference fields the agent filled between before and after. A country mapped
    from the user's own location counts as the user's; a currency defaulted from it, or
    anything taken from memory, does not."""
    return [
        name
        for name in PREFERENCE_FIELDS
        if getattr(before, name) is None
        and getattr(after, name) is not None
        and not (name == "country_code" and country_for_location(before.location))
    ]


def intake(state: ScoutState, runtime: Runtime) -> dict:
    """Parse the request, read saved preferences if a Store is present, map the country."""
    raw = (state.get("raw_request") or "").strip()
    user_id = state.get("user_id") or DEFAULT_USER_ID
    errors: list[str] = []
    assumptions: list[str] = []

    request = state.get("request")  # A form may already have filled it in.
    if request is None:
        try:
            request = llm_calls.parse_request(raw)
        except Exception as exc:
            request = rule_parse(raw)
            errors.append(
                f"intake: the LLM could not parse the request ({describe_error(exc)}); "
                "split it on the first comma instead."
            )

    request = split_remote(request)
    parsed = request  # What the user said, before any default or saved preference.
    # An anonymous run is never remembered: every visitor without a memory code shares
    # that id, so reading it would hand one person another person's preferences.
    if runtime.store is not None and user_id != DEFAULT_USER_ID:
        try:
            item = runtime.store.get(("users", user_id), "preferences")
        except Exception as exc:
            item = None
            errors.append(f"intake: could not read saved preferences ({type(exc).__name__}).")
        if item is not None:
            request, used = _apply_preferences(request, dict(item.value))
            assumptions += used

    request, filled = fill_country_and_currency(request)
    assumptions += filled
    defaulted = filled_fields(parsed, request)
    if request.country_code and request.country_code not in SUPPORTED_COUNTRIES:
        assumptions.append(f"Country '{request.country_code}' has no Adzuna job data.")

    return {
        "raw_request": raw,
        "request": request,
        "user_id": user_id,
        "defaulted_fields": defaulted,
        "clarify_rounds": 0,
        "fetch_attempt": 0,
        "api_calls": 0,
        "search_stopped": "",
        "errors": errors,
        "assumptions": assumptions,
    }
