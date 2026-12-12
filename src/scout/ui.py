"""The web UI's logic, kept free of Streamlit so it can be unit-tested.

app/streamlit_app.py only draws widgets and calls these functions. Here: turning form
fields into a HiringRequest, turning the answers typed at each pause into the resume
value the graph expects, reading the pause out of a state snapshot, and wording each
node's progress line.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from scout.schemas import HiringRequest

# Each browser session may start this many runs: every run spends jobs-API calls and
# free-tier LLM requests, and a public link can be clicked by anyone.
MAX_RUNS_PER_SESSION = 5

SENIORITY_CHOICES = ("", "intern", "junior", "mid", "senior", "lead", "executive")
WORK_MODE_CHOICES = ("", "remote", "hybrid", "onsite")


def _blank_to_none(value: str | None) -> str | None:
    return (value or "").strip() or None


def raw_request(role: str, location: str) -> str:
    """The free-text form of the request, as the CLI would receive it (kept for logs)."""
    return ", ".join(part for part in ((role or "").strip(), (location or "").strip()) if part)


def form_request(
    role: str,
    location: str,
    seniority: str = "",
    work_mode: str = "",
    currency: str = "",
) -> tuple[HiringRequest | None, str | None]:
    """The form's fields as a HiringRequest, or (None, a message saying what is wrong).

    The form already separates the fields, so no LLM parse is needed: intake uses a
    request that is already in state. Country and currency defaults are still filled
    by intake, exactly as for the CLI.
    """
    if not (role or "").strip():
        return None, "Enter the role you are hiring for."
    try:
        request = HiringRequest(
            role=role.strip(),
            location=_blank_to_none(location),
            seniority=_blank_to_none(seniority),
            work_mode=_blank_to_none(work_mode),
            currency=(_blank_to_none(currency) or "").upper() or None,
        )
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(p) for p in first["loc"])
        return None, f"{field}: {first['msg']}"
    return request, None


def pending_pause(snapshot: Any) -> dict | None:
    """The payload of the pause the run is waiting on, or None if it is not paused."""
    for interrupt in getattr(snapshot, "interrupts", ()) or ():
        if isinstance(interrupt.value, dict):
            return interrupt.value
    return None


def clarify_resume(payload: dict, typed: list[str]) -> dict:
    """The resume value for a clarify pause. A blank box means "use the default", as in
    the CLI, so the user can accept a suggestion with one click."""
    defaults = payload.get("defaults") or {}
    questions = payload.get("questions") or []
    answers = []
    for n, question in enumerate(questions):
        text = typed[n].strip() if n < len(typed) and typed[n] else ""
        answers.append(text or defaults.get(question, ""))
    return {"answers": answers}


def plan_resume(
    plan: dict,
    *,
    approve: bool,
    titles: str = "",
    where: str = "",
    max_days_old: int | None = None,
) -> dict:
    """The resume value for the plan review. Only fields the user really changed are
    sent, so an untouched box never overwrites the plan; review_plan validates the rest."""
    if approve:
        return {"action": "approve"}
    edits: dict[str, Any] = {}
    new_titles = [t.strip() for t in (titles or "").split(",") if t.strip()]
    if new_titles and new_titles != plan.get("title_variants"):
        edits["title_variants"] = new_titles
    new_where = (where or "").strip() or None
    if new_where != plan.get("where"):
        edits["where"] = new_where
    if max_days_old and max_days_old != plan.get("max_days_old"):
        edits["max_days_old"] = int(max_days_old)
    if not edits:
        return {"action": "approve"}
    return {"action": "edit", "plan": edits}


def progress_line(node: str, update: dict | None) -> str | None:
    """One readable line per finished step, or None for steps not worth showing."""
    update = update or {}
    errors = update.get("errors") or []
    note = f" ({len(errors)} issue{'s' if len(errors) != 1 else ''} noted)" if errors else ""
    if node == "intake":
        request = update.get("request")
        where = getattr(request, "location", None) or "no location"
        return f"Read the request: {getattr(request, 'role', None)}, {where}{note}"
    if node == "assess":
        clarity = update.get("clarity")
        clear = getattr(clarity, "is_clear", True)
        return ("The request is clear" if clear else "Some details need checking") + note
    if node == "apply_answers":
        return "Applied your answers" + note
    if node == "plan":
        plan = update.get("search_plan")
        titles = ", ".join(plan.title_variants) if plan else "nothing to search"
        return f"Planned the search: {titles}{note}"
    if node == "collect":
        return f"Collected {len(update.get('postings') or [])} relevant postings from the API{note}"
    if node == "broaden":
        return f"Too few postings; broadened the search (retry {update.get('fetch_attempt')})"
    if node == "analyse_batch":
        results = update.get("batch_results") or []
        count = sum(len(b.results) for b in results)
        return f"Analysed a batch of {count} postings{note}"
    if node == "aggregate":
        stats = update.get("stats")
        return f"Computed the statistics from {getattr(stats, 'relevant_postings', 0)} postings"
    if node == "write_brief":
        return "Wrote the brief" + note
    if node == "save_memory":
        return "Saved your preferences"
    return None
