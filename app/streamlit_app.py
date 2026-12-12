"""Streamlit web UI that runs the agent and handles both pauses.

    streamlit run app/streamlit_app.py

One compiled graph is cached for the whole server (st.cache_resource), so its
MemorySaver and Store outlive Streamlit's reruns. Each run gets its own thread_id in
st.session_state; when the graph pauses, the page shows the pause's inputs, and the
answer resumes the same thread with Command(resume=...). Widget logic that can be
tested lives in scout.ui; this file only draws.
"""

from __future__ import annotations

import uuid

import streamlit as st
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout.cli import run_config
from scout.config import MissingConfigError, load_env, validate_env
from scout.graph import build_graph
from scout.render import to_markdown
from scout.tools.adzuna import AdzunaClient
from scout.ui import (
    MAX_RUNS_PER_SESSION,
    SENIORITY_CHOICES,
    WORK_MODE_CHOICES,
    clarify_resume,
    form_request,
    pending_pause,
    plan_resume,
    progress_line,
    raw_request,
)

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="centered")


@st.cache_resource
def get_graph():
    """One graph per server: its checkpointer holds paused runs between reruns, and the
    in-memory Store keeps preferences for the life of the server process."""
    return build_graph(store=InMemoryStore())


def settings_or_stop():
    """Keys come from st.secrets when deployed, otherwise from .env."""
    load_env()
    try:
        return validate_env()
    except MissingConfigError as exc:
        st.error(f"Setup problem: {exc} When deployed, add the keys in the app's Secrets.")
        st.stop()


def reset_run() -> None:
    client = st.session_state.pop("client", None)
    if client is not None:
        client.close()
    for key in ("thread_id", "pause", "brief", "log", "review_plan"):
        st.session_state.pop(key, None)


def advance(graph, settings, value) -> None:
    """Start or resume the run, streaming each step into a status box, then record
    whether it paused again or finished."""
    config = run_config(
        st.session_state.thread_id,
        settings,
        client=st.session_state.client,
        auto_approve=not st.session_state.review_plan,
    )
    log: list[str] = st.session_state.setdefault("log", [])
    with st.status("Working…", expanded=True) as status:
        try:
            for chunk in graph.stream(value, config, stream_mode="updates"):
                for node, update in chunk.items():
                    line = progress_line(node, update) if node != "__interrupt__" else None
                    if line:
                        log.append(line)
                        status.write(line)
        except Exception as exc:  # Nodes record their own errors; this is a last guard.
            status.update(label="The run stopped with an error", state="error")
            st.error(f"Unexpected error: {type(exc).__name__}: {exc}")
            return
        snapshot = graph.get_state(config)
        pause = pending_pause(snapshot)
        if pause is not None:
            st.session_state.pause = pause
            status.update(label="Waiting for your input", state="complete", expanded=False)
            return
        st.session_state.pause = None
        st.session_state.brief = snapshot.values.get("brief")
        status.update(label="Done", state="complete", expanded=False)
    # The brief is kept in the session; the finished thread is dropped from the
    # checkpointer so a long-running server does not keep every run in memory.
    graph.checkpointer.delete_thread(st.session_state.thread_id)
    client = st.session_state.pop("client", None)
    if client is not None:
        client.close()


def show_request_form(graph, settings) -> None:
    runs = st.session_state.get("runs", 0)
    with st.form("request"):
        role = st.text_input("Role", placeholder="e.g. Data Analyst, or Engineer")
        location = st.text_input("Location", placeholder="e.g. Bangalore, or Texas, or remote")
        col1, col2, col3 = st.columns(3)
        seniority = col1.selectbox("Seniority (optional)", SENIORITY_CHOICES)
        work_mode = col2.selectbox("Work mode (optional)", WORK_MODE_CHOICES)
        currency = col3.text_input("Currency (optional)", placeholder="e.g. USD", max_chars=3)
        user_id = st.text_input(
            "User id (optional)", help="Your saved preferences, such as currency, use this key."
        )
        review = st.checkbox("Let me review the search plan before it runs", value=True)
        submitted = st.form_submit_button(
            "Run", type="primary", disabled=runs >= MAX_RUNS_PER_SESSION
        )
    if runs >= MAX_RUNS_PER_SESSION:
        st.warning(f"This session has used its {MAX_RUNS_PER_SESSION} runs (API quota).")
    if not submitted:
        return
    request, problem = form_request(role, location, seniority, work_mode, currency)
    if problem:
        st.error(problem)
        return
    reset_run()
    st.session_state.runs = runs + 1
    st.session_state.thread_id = uuid.uuid4().hex
    st.session_state.review_plan = review
    st.session_state.client = AdzunaClient(
        settings.adzuna_app_id,
        settings.adzuna_app_key,
        max_calls=settings.max_api_calls_per_run,
    )
    first = {
        "raw_request": raw_request(role, location),
        "request": request,
        "user_id": user_id.strip() or "anonymous",
    }
    advance(graph, settings, first)
    st.rerun()


def show_clarify(graph, settings, pause: dict) -> None:
    st.subheader("A few details first")
    st.caption(f"Round {pause.get('round', 1)}. Leave a box empty to use the suggestion.")
    defaults = pause.get("defaults") or {}
    with st.form(f"clarify-{pause.get('round', 1)}"):
        typed = [
            st.text_input(question, placeholder=f"Suggestion: {defaults.get(question, '')}")
            for question in pause.get("questions") or []
        ]
        if st.form_submit_button("Continue", type="primary"):
            advance(graph, settings, Command(resume=clarify_resume(pause, typed)))
            st.rerun()


def show_plan_review(graph, settings, pause: dict) -> None:
    plan = pause["plan"]
    st.subheader("Review the search plan")
    st.markdown(
        f"- **Titles:** {', '.join(plan['title_variants'])}\n"
        f"- **Where:** {plan.get('where') or 'whole country'} ({plan['country_code']})\n"
        f"- **Posted in the last:** {plan['max_days_old']} days\n"
        f"- **Target:** {plan['target_postings']} postings, "
        f"{plan['min_relevant']} relevant needed"
    )
    with st.form("plan-review"):
        titles = st.text_input("Titles (comma-separated)", ", ".join(plan["title_variants"]))
        where = st.text_input("Where (empty for the whole country)", plan.get("where") or "")
        days = st.number_input(
            "Posted in the last N days", min_value=1, max_value=60, value=plan["max_days_old"]
        )
        col1, col2 = st.columns(2)
        approve = col1.form_submit_button("Approve and search", type="primary")
        edit = col2.form_submit_button("Search with my edits")
    if approve or edit:
        resume = plan_resume(
            plan, approve=approve, titles=titles, where=where, max_days_old=int(days)
        )
        advance(graph, settings, Command(resume=resume))
        st.rerun()


def show_brief(brief) -> None:
    st.markdown(to_markdown(brief))
    col1, col2 = st.columns(2)
    col1.download_button(
        "Download JSON",
        brief.model_dump_json(indent=2),
        file_name="brief.json",
        mime="application/json",
    )
    col2.download_button(
        "Download Markdown", to_markdown(brief), file_name="brief.md", mime="text/markdown"
    )
    with st.expander("Run notes (raw)"):
        st.json(brief.run_notes.model_dump(mode="json"))


def main() -> None:
    st.title("Talent Market Scout")
    st.caption(
        "Turns a hiring request into a market brief from live job postings (Adzuna). "
        "Every number is computed from the postings, with the posting count behind it."
    )
    settings = settings_or_stop()
    graph = get_graph()

    pause = st.session_state.get("pause")
    brief = st.session_state.get("brief")
    if pause and pause.get("kind") == "clarify":
        show_clarify(graph, settings, pause)
    elif pause and pause.get("kind") == "plan_review":
        show_plan_review(graph, settings, pause)
    elif brief is not None:
        if st.button("New search"):
            reset_run()
            st.rerun()
        show_brief(brief)
        if st.session_state.get("log"):
            with st.expander("Steps taken"):
                st.markdown("\n".join(f"- {line}" for line in st.session_state.log))
    else:
        show_request_form(graph, settings)


main()
