"""Save-memory node: store confirmed user preferences for later runs.

Only values the user gave are saved, never a field in defaulted_fields: a currency the
agent defaulted from Bangalore must not become this user's currency for a Texas search.
Anonymous runs are never saved, since every visitor without an id would share them.
"""

from __future__ import annotations

from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore

from scout.nodes.intake import DEFAULT_USER_ID, PREFERENCE_FIELDS
from scout.state import ScoutState

PREFERENCES_KEY = "preferences"


def namespace(user_id: str) -> tuple[str, str]:
    return ("users", user_id)


def load_preferences(store: BaseStore, user_id: str) -> dict[str, str]:
    """What is saved for this user id; {} when nothing is. The run and the web UI's
    "Check my preferences" both read through here, so they always agree."""
    item = store.get(namespace(user_id), PREFERENCES_KEY)
    return dict(item.value) if item else {}


def forget_preferences(store: BaseStore, user_id: str) -> None:
    """Delete this user id's saved preferences; other ids are untouched."""
    store.delete(namespace(user_id), PREFERENCES_KEY)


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
    user_id = state["user_id"]  # Not anonymous, checked above.
    try:
        merged = {**load_preferences(runtime.store, user_id), **confirmed}
        runtime.store.put(namespace(user_id), PREFERENCES_KEY, merged)
    except Exception as exc:  # Memory is a bonus; the brief is already made.
        return {"errors": [f"save_memory: could not save preferences ({type(exc).__name__})."]}
    return {}
