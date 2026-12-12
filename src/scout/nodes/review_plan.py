"""review_plan: the second pause. The user approves the search plan or edits it.

Like ask_user, only cheap reads come before `interrupt()`. The auto-approve check reads
the run's config, which is the same on resume, so the node takes the same path both
times and LangGraph's resume bookkeeping stays in step.
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from pydantic import ValidationError

from scout.schemas import SearchPlan
from scout.state import ScoutState

# Fields a user may edit. Thresholds such as min_relevant stay design decisions.
EDITABLE_FIELDS = ("title_variants", "where", "country_code", "max_days_old", "seniority")


def review_plan(state: ScoutState, config: RunnableConfig) -> dict:
    """Pause with the plan; apply an edit if the user sends one."""
    if (config.get("configurable") or {}).get("auto_approve_plan"):
        return {}
    plan = state.get("search_plan")
    if plan is None:  # Nothing was planned (e.g. unsupported country); nothing to review.
        return {}

    decision = interrupt({"kind": "plan_review", "plan": plan.model_dump(mode="json")})

    action = decision.get("action", "approve") if isinstance(decision, dict) else "approve"
    if action != "edit":
        return {}
    edits: dict[str, Any] = {
        k: v for k, v in (decision.get("plan") or {}).items() if k in EDITABLE_FIELDS
    }
    if not edits:
        return {}
    try:
        edited = SearchPlan.model_validate({**plan.model_dump(), **edits})
    except ValidationError as exc:
        return {
            "errors": [
                f"review_plan: edit rejected, kept the original plan "
                f"({exc.error_count()} invalid field(s))."
            ]
        }
    return {
        "search_plan": edited,
        "assumptions": [f"Search plan edited by the user: changed {', '.join(sorted(edits))}."],
    }
