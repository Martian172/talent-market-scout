"""Save-memory node: store confirmed user preferences for later runs.

Only values the user gave are saved, never a field in defaulted_fields: a currency the
agent defaulted from Bangalore must not become this user's currency for a Texas search.
Anonymous runs are never saved, since every visitor without an id would share them.
"""

from __future__ import annotations

from langgraph.runtime import Runtime

from scout.nodes.intake import DEFAULT_USER_ID, PREFERENCE_FIELDS
from scout.state import ScoutState

PREFERENCES_KEY = "preferences"


def namespace(user_id: str) -> tuple[str, str]:
    return ("users", user_id)


def confirmed_preferences(state: ScoutState) -> dict[str, str]:
    """Preference fields set in the final request that the agent did not fill itself."""
    request = state.get("request")
    if request is None:
        return {}
    defaulted = set(state.get("defaulted_fields", []))
    return {
        name: getattr(request, name)
        for name in PREFERENCE_FIELDS
        if getattr(request, name) is not None and name not in defaulted
    }


def save_memory(state: ScoutState, runtime: Runtime) -> dict:
    if runtime.store is None or state.get("brief") is None:
        return {}  # No store configured, or the run did not finish a brief.
    if (state.get("user_id") or DEFAULT_USER_ID) == DEFAULT_USER_ID:
        return {}  # Anonymous runs share one id, so they are never remembered.
    confirmed = confirmed_preferences(state)
    if not confirmed:
        return {}
    space = namespace(state.get("user_id") or DEFAULT_USER_ID)
    try:
        saved = runtime.store.get(space, PREFERENCES_KEY)
        merged = {**(dict(saved.value) if saved else {}), **confirmed}
        runtime.store.put(space, PREFERENCES_KEY, merged)
    except Exception as exc:  # Memory is a bonus; the brief is already made.
        return {"errors": [f"save_memory: could not save preferences ({type(exc).__name__})."]}
    return {}
