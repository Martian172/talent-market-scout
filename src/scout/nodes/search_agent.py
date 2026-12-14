"""search_agent: the model decides which searches to run; code enforces the limits.

The model sees the approved plan and the progress so far, and answers with search_jobs
tool calls or with a short sentence when it is done. Hard limits are not left to the
model: the node stops calling it once the call budget is used, the target is reached,
or the jobs API has said "Stop searching", and it trims any calls beyond the budget.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from scout import llm_calls, prompts
from scout.config import DEFAULT_MAX_API_CALLS_PER_RUN
from scout.llm import describe_error
from scout.schemas import SearchPlan
from scout.state import ScoutState
from scout.tools.adzuna import SUPPORTED_COUNTRIES, search_jobs

TOOLS = [search_jobs]
KICKOFF = "Start the search for this plan."


def call_cap(config: RunnableConfig | None) -> int:
    """The run's tool-call budget, set by the caller (CLI or UI) from the settings."""
    value = ((config or {}).get("configurable") or {}).get("max_api_calls")
    return int(value) if value else DEFAULT_MAX_API_CALLS_PER_RUN


def last_tool_messages(messages: list[AnyMessage]) -> list[ToolMessage]:
    """The tool results since the model's last turn (the trailing ToolMessages)."""
    trailing: list[ToolMessage] = []
    for message in reversed(messages):
        if not isinstance(message, ToolMessage):
            break
        trailing.append(message)
    return list(reversed(trailing))


def stop_reason(state: ScoutState, cap: int) -> str | None:
    """Why the search must stop without asking the model, or None to carry on."""
    plan = state.get("search_plan")
    if plan is None:
        return "there is no search plan"
    if state.get("api_calls", 0) >= cap:
        return f"the call budget of {cap} is used up"
    if len(state.get("postings") or []) >= plan.target_postings:
        return f"the target of {plan.target_postings} postings is reached"
    if state.get("search_stopped"):
        return f"the jobs API stopped the search ({state['search_stopped']})"
    if plan.country_code not in SUPPORTED_COUNTRIES:
        return f"Adzuna has no job data for country '{plan.country_code}'"
    return None


def system_prompt(plan: SearchPlan, state: ScoutState, cap: int) -> str:
    return prompts.SEARCH_AGENT.format(
        titles=", ".join(plan.title_variants),
        where=plan.where or "whole country (leave location empty)",
        country=plan.country_code,
        max_days_old=plan.max_days_old,
        relevant=len(state.get("postings") or []),
        target=plan.target_postings,
        needed=max(plan.target_postings - len(state.get("postings") or []), 0),
        calls_used=state.get("api_calls", 0),
        calls_cap=cap,
    )


def _fixed_args(args: dict[str, Any], plan: SearchPlan) -> dict[str, Any]:
    """The model picks the title and page; the place, country, dates and remote filter
    are the ones the user approved, so a drifting model cannot search somewhere else."""
    title = str(args.get("title") or plan.title_variants[0])
    if plan.remote and "remote" not in title.casefold():
        title = f"{title} remote"  # Adzuna matches every word, so this keeps remote roles.
    return {
        "title": title,
        "page": int(args.get("page") or 1),
        "location": plan.where or "",
        "country_code": plan.country_code,
        "max_days_old": plan.max_days_old,
    }


def searched_titles(messages: list[AnyMessage]) -> set[str]:
    """Titles already searched this run (as sent, with any "remote" added), any page."""
    return {
        str((call.get("args") or {}).get("title", "")).casefold()
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    }


def _fallback_calls(
    plan: SearchPlan, budget: int, skip: set[str] | None = None, start: int = 1
) -> AIMessage | None:
    """If the model is unavailable, search the first page of each title variant not yet
    searched ourselves: deterministic, and it never repeats a search. None if every
    variant has been searched or no calls are left."""
    skip = skip or set()
    titles = [
        t
        for t in plan.title_variants
        if _fixed_args({"title": t}, plan)["title"].casefold() not in skip
    ][:budget]
    if not titles:
        return None
    calls = [
        {
            "name": search_jobs.name,
            "args": _fixed_args({"title": title, "page": 1}, plan),
            "id": f"fallback-{start}-{n}",
            "type": "tool_call",
        }
        for n, title in enumerate(titles, start=1)
    ]
    return AIMessage(content="", tool_calls=calls)


def search_agent(state: ScoutState, config: RunnableConfig) -> dict:
    """One agent turn: stop, or ask the model for its next tool calls."""
    cap = call_cap(config)
    messages = state.get("messages") or []
    reason = stop_reason({**state, "messages": messages}, cap)
    if reason is not None:
        plan = state.get("search_plan")
        if plan is not None and plan.country_code not in SUPPORTED_COUNTRIES:
            if state.get("search_stopped") == "unsupported_country":
                return {}
            return {
                "search_stopped": "unsupported_country",
                "errors": [f"search_agent: {reason}; no search was made."],
            }
        if "budget" in reason:  # Broadening cannot help without calls left.
            return {"search_stopped": "budget", "errors": [f"search_agent: {reason}."]}
        return {}

    plan: SearchPlan = state["search_plan"]
    budget = cap - state.get("api_calls", 0)
    new: list[AnyMessage] = [] if messages else [HumanMessage(KICKOFF)]
    errors: list[str] = []
    try:
        reply = llm_calls.search_step(system_prompt(plan, state, cap), [*messages, *new], TOOLS)
    except Exception as exc:
        # Search the first page of every title variant not searched yet; once all have
        # been searched, stop with what was found rather than guess at more pages.
        fallback = _fallback_calls(plan, budget, searched_titles(messages), start=len(messages) + 1)
        if fallback is None:
            return {"errors": [f"search_agent: the model failed ({describe_error(exc)})."]}
        errors.append(
            f"search_agent: the model failed ({describe_error(exc)}); searched the first "
            "page of each title variant not yet searched instead."
        )
        return {"messages": [*new, fallback], "errors": errors}

    if reply.tool_calls:
        calls = [
            {**call, "args": _fixed_args(call.get("args") or {}, plan)}
            for call in reply.tool_calls
            if call.get("name") == search_jobs.name
        ]
        if len(calls) > budget:
            errors.append(
                f"search_agent: the model asked for {len(calls)} searches but only "
                f"{budget} calls were left; ran {budget}."
            )
            calls = calls[:budget]
        reply = reply.model_copy(update={"tool_calls": calls})
    return {"messages": [*new, reply], "errors": errors}
