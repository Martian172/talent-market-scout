"""Streamlit web UI that runs the agent and handles both pauses.

    streamlit run app/streamlit_app.py

One compiled graph is cached for the whole server (st.cache_resource), so its
MemorySaver and Store outlive Streamlit's reruns. Each run gets its own thread_id in
st.session_state; when the graph pauses, the page shows the pause's inputs, and the
answer resumes the same thread with Command(resume=...). Logic that can be tested
lives in scout.ui; this file only draws. The theme is in .streamlit/config.toml.
"""

from __future__ import annotations

import hashlib
import html
import sys
import uuid
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

SCOUT_SRC = Path(__file__).resolve().parents[1] / "src" / "scout"


def scout_fingerprint(root: Path = SCOUT_SRC) -> str:
    """Changes whenever a file of the agent package changes (a pull updates mtimes)."""
    digest = hashlib.sha1()
    for path in sorted(root.rglob("*.py")):
        digest.update(f"{path}:{path.stat().st_mtime_ns}".encode())
    return digest.hexdigest()


@st.cache_resource
def loaded_code() -> dict:
    """Which agent code this server process has imported, kept across reruns."""
    return {}


def reload_agent_code_if_changed() -> None:
    """Streamlit Cloud pulls each push but keeps the server process, its imported
    `scout` modules and the cached graph, so a change under src/scout would only take
    effect after a manual reboot. When that code changes, forget the modules and the
    cached resources: the imports below then load the new code and the graph is rebuilt.
    Runs already in flight keep the code they started with."""
    now = scout_fingerprint()
    if loaded_code().get("fingerprint") not in (None, now):
        for name in [n for n in sys.modules if n == "scout" or n.startswith("scout.")]:
            del sys.modules[name]
        st.cache_resource.clear()
    loaded_code()["fingerprint"] = now


reload_agent_code_if_changed()
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout.cli import open_shared_store, run_config
from scout.config import MEMORY_PATH, MissingConfigError, load_env, validate_env
from scout.graph import build_graph
from scout.nodes.save_memory import forget_preferences, load_preferences
from scout.render import to_markdown
from scout.tools.adzuna import AdzunaClient
from scout.ui import (
    CONFIDENCE_DOTS,
    EXAMPLES,
    MAX_RUNS_PER_SESSION,
    OUTLOOK_LOOK,
    SENIORITY_CHOICES,
    STEPS,
    WORK_MODE_CHOICES,
    check_code,
    clarify_resume,
    current_step,
    describe_preferences,
    filtered_rows,
    form_request,
    freshness_buckets,
    memory_choice,
    new_memory_code,
    pending_pause,
    plan_resume,
    posting_rows,
    progress_line,
    raw_request,
    removal_counts,
    removal_line,
    short_money,
)

st.set_page_config(
    page_title="Talent Market Scout", page_icon=":material/travel_explore:", layout="wide"
)

ACCENT = "#00836d"  # Validated against the card surface: contrast >= 3:1, chroma >= 0.1.
INK, MUTED, RULE = "#1e2b27", "#5d6b66", "#e8e3d8"
SESSION_KEYS = (
    "thread_id",
    "pause",
    "brief",
    "stats",
    "postings",
    "filtered",
    "log",
    "review_plan",
    "show_code",  # memory_code is left alone: it is kept across runs.
)

CSS = """
<style>
[data-testid="stMainBlockContainer"] { max-width: 1120px; padding-top: 2.2rem; }
[data-testid="stDecoration"] { display: none; }
.tms-overline { font-size: .72rem; letter-spacing: .14em; text-transform: uppercase;
  color: #5d6b66; font-weight: 600; margin-bottom: .35rem; }
.tms-display { font-family: Fraunces, Georgia, serif; font-weight: 500; font-size: 2.5rem;
  line-height: 1.08; color: #1e2b27; margin: 0 0 .5rem 0; letter-spacing: -.01em; }
.tms-lede { color: #4a5853; font-size: 1.04rem; max-width: 62ch; margin-bottom: 1.2rem; }
.tms-steps { display: flex; gap: .5rem; flex-wrap: wrap; margin: .4rem 0 1.6rem 0; }
.tms-step { display: inline-flex; align-items: center; gap: .45rem; padding: .32rem .8rem
  .32rem .38rem; border-radius: 999px; border: 1px solid #e2dccf; color: #5d6b66;
  font-size: .86rem; background: #fbfaf6; }
.tms-step b { display: inline-grid; place-items: center; width: 1.45rem; height: 1.45rem;
  border-radius: 999px; background: #efebe1; font-size: .76rem; font-weight: 600; }
.tms-step.done { color: #00705d; border-color: #bfdcd3; }
.tms-step.done b { background: #dcefe9; color: #00705d; }
.tms-step.now { color: #ffffff; background: #00836d; border-color: #00836d; }
.tms-step.now b { background: rgba(255,255,255,.2); color: #fff; }
.tms-card { background: #fffdf8; border: 1px solid #e2dccf; border-radius: 14px;
  padding: 1.5rem 1.6rem; }
.tms-hero-title { font-family: Fraunces, Georgia, serif; font-size: 2.1rem; font-weight: 500;
  line-height: 1.1; color: #1e2b27; margin: .1rem 0 .2rem 0; }
.tms-hero-sub { color: #5d6b66; font-size: 1.02rem; margin-bottom: 1.1rem; }
.tms-summary { color: #2c3a35; font-size: 1.02rem; line-height: 1.6; max-width: 75ch; }
.tms-outlook { display: flex; gap: .9rem; align-items: flex-start; border-radius: 12px;
  padding: .9rem 1.1rem; border: 1px solid; margin-top: 1.1rem; }
.tms-outlook .icon { font-size: 1.05rem; line-height: 1.5rem; }
.tms-outlook .label { font-weight: 600; font-size: .98rem; }
.tms-outlook .reason { font-size: .92rem; opacity: .92; margin-top: .1rem; }
.tone-good { background: #e7f1e9; color: #1f6b3a; border-color: #c5dfcc; }
.tone-warn { background: #f8eed9; color: #7f5306; border-color: #ecd6a8; }
.tone-hard { background: #f6e3dd; color: #93351f; border-color: #e8c2b6; }
.tms-chip { display: inline-block; font-size: .76rem; padding: .12rem .55rem;
  border-radius: 999px; border: 1px solid #e2dccf; color: #5d6b66; background: #fbfaf6;
  margin-right: .35rem; }
.tms-chip.conf-High { color: #00705d; border-color: #bfdcd3; background: #eef7f4; }
.tms-chip.conf-Medium { color: #7f5306; border-color: #ecd6a8; background: #fbf5e8; }
.tms-chip.conf-Low { color: #6b6257; border-color: #e2dccf; background: #f4f1ea; }
.tms-finding { font-size: 1rem; color: #1e2b27; line-height: 1.55; margin: .55rem 0 .2rem 0; }
.tms-section { font-family: Fraunces, Georgia, serif; font-size: 1.25rem; font-weight: 500;
  color: #1e2b27; margin: .6rem 0 .2rem 0; }
.tms-note { color: #5d6b66; font-size: .86rem; }
.tms-tile-label { font-size: .72rem; letter-spacing: .1em; text-transform: uppercase;
  color: #5d6b66; font-weight: 600; }
.tms-tile-value { font-family: Fraunces, Georgia, serif; font-size: 1.35rem; color: #1e2b27;
  margin-top: .25rem; }
.tms-skill { display: inline-block; padding: .28rem .7rem; margin: .3rem .35rem 0 0;
  border-radius: 999px; background: #eef7f4; color: #00705d; border: 1px solid #bfdcd3;
  font-size: .88rem; }
.tms-range { position: relative; height: 10px; border-radius: 999px; background: #efebe1;
  margin: 2.2rem 0 .6rem 0; }
.tms-range .band { position: absolute; top: 0; bottom: 0; border-radius: 999px;
  background: #00836d; opacity: .85; }
.tms-range .median { position: absolute; top: -7px; width: 3px; height: 24px;
  background: #1e2b27; border-radius: 2px; }
.tms-range .tag { position: absolute; top: -1.9rem; transform: translateX(-50%);
  font-size: .8rem; color: #1e2b27; white-space: nowrap; font-weight: 600; }
.tms-range-ends { position: relative; height: 2.6rem; font-size: .82rem; color: #1e2b27; }
.tms-range-ends span { position: absolute; transform: translateX(-100%); text-align: right;
  padding-right: .3rem; line-height: 1.25; }
.tms-range-ends span.hi { transform: none; text-align: left; padding: 0 0 0 .3rem; }
.tms-range-ends small { color: #5d6b66; font-size: .74rem; }
.tms-evidence a { color: #00705d; }
.tms-evidence li { margin-bottom: .2rem; font-size: .9rem; }
[data-testid="stMetric"] { background: #fffdf8; border: 1px solid #e2dccf;
  border-radius: 12px; padding: .9rem 1.05rem; }
[data-testid="stMetricLabel"] p { font-size: .78rem; letter-spacing: .06em;
  text-transform: uppercase; color: #5d6b66; font-weight: 600; }
[data-testid="stMetricValue"] { font-family: Fraunces, Georgia, serif; font-weight: 500; }
[data-testid="stSidebar"] { background: #efebe1; }
[data-testid="stForm"] { background: #fffdf8; padding: 1.4rem 1.5rem; }
.tms-examples-head { font-weight: 600; font-size: .92rem; margin: 1.1rem 0 .35rem .1rem; }
.tms-examples-head span { font-weight: 400; color: #5d6b66; font-size: .84rem; }
[data-testid="stMain"] .stButton button { justify-content: flex-start; background: #fffdf8; }
[data-testid="stMain"] .stButton button[kind="primary"] { background: #00836d; }
</style>
"""


def esc(text: object) -> str:
    """HTML-escape text for st.markdown, and stop "$" from starting a maths formula."""
    return html.escape(str(text)).replace("$", "&#36;")


@st.cache_resource
def get_graph():
    """One graph per server: its checkpointer holds paused runs between reruns. Saved
    preferences go to the SQLite file the CLI uses, so they survive a restart; if the
    disk cannot be written, they are kept in memory until the server stops."""
    try:
        store, lasting = open_shared_store(Path(MEMORY_PATH)), True
    except Exception:  # A read-only disk must not stop the app; memory is a bonus.
        store, lasting = InMemoryStore(), False
    graph = build_graph(store=store)
    graph.lasting_memory = lasting  # Read by the form's help text.
    return graph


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
    for key in SESSION_KEYS:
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
    with st.status("Scouting the market…", expanded=True) as status:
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
        stats = snapshot.values.get("stats")
        st.session_state.stats = stats
        # Keep only the postings the numbers are built on, for the evidence links.
        keep = set(stats.posting_ids) if stats else set()
        st.session_state.postings = [
            p for p in snapshot.values.get("postings") or [] if p.id in keep
        ]
        st.session_state.filtered = snapshot.values.get("filtered_out") or []
        status.update(label="Done", state="complete", expanded=False)
    # The brief is kept in the session; the finished thread is dropped from the
    # checkpointer so a long-running server does not keep every run in memory.
    graph.checkpointer.delete_thread(st.session_state.thread_id)
    client = st.session_state.pop("client", None)
    if client is not None:
        client.close()


# --- Page furniture -----------------------------------------------------------------------


def masthead(step: int) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    if step == 0:
        st.markdown(
            '<div class="tms-overline">Talent Market Scout</div>'
            '<div class="tms-display">What does hiring for this role look like right now?'
            "</div>"
            '<div class="tms-lede">Describe a role and a place. The scout reads live job '
            "postings, asks when something is unclear, and lets you check its search "
            "before it runs. Every number in the brief is counted from the postings, and "
            "you can open the postings behind it.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<div class="tms-overline">Talent Market Scout</div>', unsafe_allow_html=True)
    chips = []
    for n, name in enumerate(STEPS):
        state = "done" if n < step else "now" if n == step else ""
        mark = "✓" if n < step else str(n + 1)
        chips.append(f'<span class="tms-step {state}"><b>{mark}</b>{esc(name)}</span>')
    st.markdown(f'<div class="tms-steps">{"".join(chips)}</div>', unsafe_allow_html=True)


def sidebar() -> None:
    runs = st.session_state.get("runs", 0)
    with st.sidebar:
        st.markdown('<div class="tms-section">How it works</div>', unsafe_allow_html=True)
        st.markdown(
            "1. You name a role and a place.\n"
            "2. If something is vague, it asks, and suggests an answer.\n"
            "3. You approve or edit the search plan.\n"
            "4. It searches live postings and filters out the off-target ones.\n"
            "5. Python counts everything; the model only words the brief."
        )
        st.divider()
        st.progress(
            min(runs / MAX_RUNS_PER_SESSION, 1.0),
            text=f"Runs this session: {runs} of {MAX_RUNS_PER_SESSION}",
        )
        st.caption(
            "Postings come from the Adzuna jobs API. They show demand, not how many "
            "candidates exist, so the outlook is an informed estimate."
        )


# --- Step 1: the request ------------------------------------------------------------------


def fill_example(example) -> None:
    """Copy the chosen example into the form's boxes before they are drawn."""
    st.session_state.role = example.role
    st.session_state.location = example.location


def show_request_form(graph, settings) -> None:
    runs = st.session_state.get("runs", 0)
    left, right = st.columns([3, 2], gap="large")
    with right:
        show_memory_card(graph)
    with left, st.form("request", border=True):
        st.markdown('<div class="tms-section">Your hiring request</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        role = col1.text_input("Role", key="role", placeholder="Data Analyst, or Engineer")
        location = col2.text_input(
            "Location", key="location", placeholder="Bangalore, Texas, or remote"
        )
        with st.expander("More options"):
            col1, col2, col3 = st.columns(3)
            seniority = col1.selectbox("Seniority", SENIORITY_CHOICES, format_func=_or_any)
            work_mode = col2.selectbox("Work mode", WORK_MODE_CHOICES, format_func=_or_any)
            currency = col3.text_input("Currency", placeholder="USD", max_chars=3)
        review = st.toggle("Let me review the search plan before it runs", value=True)
        submitted = st.form_submit_button(
            "Scout the market",
            type="primary",
            icon=":material/travel_explore:",
            disabled=runs >= MAX_RUNS_PER_SESSION,
        )
    with left:
        show_examples()
    if runs >= MAX_RUNS_PER_SESSION:
        st.warning(f"This session has used its {MAX_RUNS_PER_SESSION} runs (API quota).")
    if not submitted:
        return
    request, problem = form_request(role, location, seniority, work_mode, currency)
    typed_code = st.session_state.get("memory_input", "")
    user_id, code, code_problem = memory_choice(
        typed_code, st.session_state.get("remember", False), st.session_state.get("memory_code")
    )
    if problem or code_problem:
        st.error(problem or code_problem)
        return
    new_code = code is not None and code != st.session_state.get("memory_code")
    reset_run()
    st.session_state.runs = runs + 1
    if code is not None:
        st.session_state.memory_code = code  # Kept across runs; reset_run leaves it.
    st.session_state.show_code = new_code and not typed_code.strip()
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
        "user_id": user_id,
    }
    advance(graph, settings, first)
    st.rerun()


def show_examples() -> None:
    """A compact 2 x 2 grid under the form; each button fills the form in, and its
    tooltip says which path through the agent it shows."""
    st.markdown(
        '<div class="tms-examples-head">Try an example <span>· hover one to see what it '
        "shows</span></div>",
        unsafe_allow_html=True,
    )
    columns = st.columns(2, gap="small")
    for i, example in enumerate(EXAMPLES):
        columns[i % 2].button(
            example.label,
            key=f"example-{example.label}",
            on_click=fill_example,
            args=(example,),
            help=example.shows,
            icon=":material/north_west:",
            width="stretch",
        )


def show_memory_card(graph) -> None:
    """The memory code lives outside the request form, so its Check button can
    answer at once without starting a search. The form reads these boxes on submit."""
    code = st.session_state.get("memory_code")
    if code and not st.session_state.get("memory_input"):
        st.session_state.memory_input = code  # The code made or used earlier this session.
    if "remember" not in st.session_state:
        st.session_state.remember = bool(code)
    with st.container(border=True):
        st.markdown('<div class="tms-section">Your saved preferences</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="tms-note"><b>Have a code?</b> Paste it below (Ctrl+V) and click '
            "<b>Check</b>. <b>No code yet?</b> Click <b>Get a code</b>, then run a search "
            "with a currency or seniority set: they are saved under it.</div>",
            unsafe_allow_html=True,
        )
        st.text_input(
            "Memory code",
            key="memory_input",
            placeholder="scout-abcd-efgh",
            on_change=lambda: st.session_state.pop("memory_check", None),
        )
        st.checkbox(
            "Remember my preferences",
            key="remember",
            help=(
                "Saves your currency, country and seniority under a private code. The code "
                "works like a password: anyone who has it gets those preferences, and "
                "nothing else. Searches are never saved."
                + (
                    ""
                    if getattr(graph, "lasting_memory", True)
                    else " On this server they last only until it restarts."
                )
            ),
        )
        check, new = st.columns(2, gap="small")
        check.button(
            "Check",
            key="check-preferences",
            help="Show what is saved for this code. No search runs.",
            on_click=check_saved,
            args=(graph,),
            icon=":material/manage_search:",
            width="stretch",
        )
        new.button(
            "Get a code",
            key="new-code",
            help="Make a new private code and use it for your next searches.",
            on_click=make_code,
            icon=":material/key:",
            width="stretch",
        )
        show_memory_check(graph)


def make_code() -> None:
    """A new code goes straight into the box, with Remember ticked, so the next search
    saves under it. Nothing is stored until a search finishes."""
    code = new_memory_code()
    st.session_state.memory_code = code
    st.session_state.memory_input = code
    st.session_state.remember = True
    st.session_state.memory_check = {"new_code": code}


def check_saved(graph) -> None:
    """Look up the typed code's preferences; no search, no API call."""
    user_id, problem = check_code(st.session_state.get("memory_input"))
    if problem:
        st.session_state.memory_check = {"problem": problem}
        return
    try:
        prefs = load_preferences(graph.store, user_id)
    except Exception:  # A store failure must not break the page.
        st.session_state.memory_check = {"problem": "Could not read saved preferences now."}
        return
    st.session_state.memory_check = {"user_id": user_id, "prefs": prefs}


def forget_saved(graph, user_id: str) -> None:
    try:
        forget_preferences(graph.store, user_id)
    except Exception:
        st.session_state.memory_check = {"problem": "Could not forget them now; try again."}
        return
    st.session_state.memory_check = {"forgotten": True}


def show_memory_check(graph) -> None:
    result = st.session_state.get("memory_check")
    if not result:
        return
    if result.get("problem"):
        st.error(result["problem"])
    elif result.get("new_code"):
        st.code(result["new_code"], language=None)
        st.caption(
            "Your new code, already in the box. Copy it (button on the right) and keep it: "
            "it is the only way to get your preferences back. Treat it like a password."
        )
    elif result.get("forgotten"):
        st.success("Forgotten. Runs with this code now start fresh.")
    elif not result["prefs"]:
        st.info(
            "Nothing saved for this code yet. Run a search with Remember ticked and a "
            "currency or seniority set."
        )
    else:
        chips = " ".join(
            f'<span class="tms-chip">{esc(label)} <b>{esc(value)}</b></span>'
            for label, value in describe_preferences(result["prefs"])
        )
        st.markdown(chips, unsafe_allow_html=True)
        st.caption("Filled in for you when you leave those boxes empty.")
        with st.popover("Forget…", icon=":material/delete:"):
            st.caption("This deletes the saved preferences for this code. It cannot be undone.")
            st.button(
                "Forget these preferences",
                type="primary",
                on_click=forget_saved,
                args=(graph, result["user_id"]),
            )


def _or_any(choice: str) -> str:
    return choice.capitalize() if choice else "Any"


# --- Step 2 and 3: the two pauses ---------------------------------------------------------


def show_clarify(graph, settings, pause: dict) -> None:
    st.subheader("A few details first")
    st.caption(
        f"Round {pause.get('round', 1)}. Each box shows a suggestion; leave it empty to accept it."
    )
    defaults = pause.get("defaults") or {}
    with st.form(f"clarify-{pause.get('round', 1)}"):
        typed = [
            st.text_input(question, placeholder=f"Suggestion: {defaults.get(question, '')}")
            for question in pause.get("questions") or []
        ]
        if st.form_submit_button("Continue", type="primary", icon=":material/arrow_forward:"):
            advance(graph, settings, Command(resume=clarify_resume(pause, typed)))
            st.rerun()


def show_plan_review(graph, settings, pause: dict) -> None:
    plan = pause["plan"]
    st.subheader("Review the search plan")
    st.caption("This is what the scout will search for. Approve it, or change it first.")
    where = plan.get("where") or "Whole country"
    tiles = [
        ("Searching for", f"{len(plan['title_variants'])} job titles"),
        ("Where", f"{where} ({plan['country_code'].upper()})"),
        ("Posted in the last", f"{plan['max_days_old']} days"),
        ("Needs at least", f"{plan['min_relevant']} postings"),
    ]
    for col, (label, value) in zip(st.columns(4), tiles, strict=True):
        col.markdown(
            f'<div class="tms-card"><div class="tms-tile-label">{esc(label)}</div>'
            f'<div class="tms-tile-value">{esc(value)}</div></div>',
            unsafe_allow_html=True,
        )
    st.write("")
    with st.form("plan-review"):
        titles = st.multiselect(
            "Job titles to search",
            plan["title_variants"],
            default=plan["title_variants"],
            accept_new_options=True,
            help="Remove a title, or type a new one and press Enter.",
        )
        col1, col2 = st.columns(2)
        place = col1.text_input("Where (empty for the whole country)", plan.get("where") or "")
        days = col2.slider("Posted in the last N days", 1, 60, int(plan["max_days_old"]))
        col1, col2, _ = st.columns([1, 1, 2.4])
        approve = col1.form_submit_button(
            "Approve and search", type="primary", icon=":material/check:"
        )
        edit = col2.form_submit_button("Search with my edits", icon=":material/edit:")
    if approve or edit:
        resume = plan_resume(
            plan, approve=approve, titles=", ".join(titles), where=place, max_days_old=int(days)
        )
        advance(graph, settings, Command(resume=resume))
        st.rerun()


# --- Step 4: the brief --------------------------------------------------------------------


def show_brief(brief, stats, postings) -> None:
    look, icon = OUTLOOK_LOOK.get(brief.hiring_outlook.label, ("warn", "◆"))
    top, actions = st.columns([5, 2], vertical_alignment="bottom")
    with top:
        st.markdown(
            f'<div class="tms-overline">Market brief · '
            f"{brief.generated_at:%d %b %Y}</div>"
            f'<div class="tms-hero-title">{esc(brief.role)}</div>'
            f'<div class="tms-hero-sub">{esc(brief.location)}</div>',
            unsafe_allow_html=True,
        )
    with actions:
        if st.button("New search", icon=":material/refresh:", width="stretch"):
            reset_run()
            st.rerun()
    st.markdown(
        f'<div class="tms-card"><div class="tms-summary">{esc(brief.summary)}</div>'
        f'<div class="tms-outlook tone-{look}"><span class="icon">{icon}</span><div>'
        f'<div class="label">Hiring outlook: {esc(brief.hiring_outlook.label)}</div>'
        f'<div class="reason">{esc(brief.hiring_outlook.reason)}</div></div></div></div>',
        unsafe_allow_html=True,
    )
    if st.session_state.get("show_code") and st.session_state.get("memory_code"):
        memory_code_callout(st.session_state.memory_code)
    st.write("")
    metrics(brief, stats)
    st.write("")
    findings, market, ad, table, notes = st.tabs(
        ["Findings", "Market charts", "For the job ad", "Postings", "Run notes"]
    )
    with findings:
        show_findings(brief, postings)
    with market:
        show_charts(stats)
    with ad:
        show_recommendations(brief, stats)
    with table:
        show_postings(brief, stats, postings, st.session_state.get("filtered") or [])
    with notes:
        show_run_notes(brief)
    downloads(brief)


def memory_code_callout(code: str) -> None:
    """Show a newly made code once, with a copy button. Nothing else shows codes."""
    with st.container(border=True):
        st.markdown(
            '<div class="tms-tile-label">Your memory code</div><div class="tms-note">Keep '
            "it to reuse your currency, country and seniority next time: paste it under "
            "More options. Anyone with the code gets those preferences, so treat it like a "
            "password.</div>",
            unsafe_allow_html=True,
        )
        st.code(code, language=None)


def metrics(brief, stats) -> None:
    notes = brief.run_notes
    pay = stats.salary if stats else None
    cols = st.columns(4)
    cols[0].metric(
        "Relevant postings",
        notes.postings_analysed,
        help=f"{notes.postings_fetched} fetched; duplicates and off-target postings removed.",
    )
    cols[1].metric("Employers hiring", stats.distinct_employers if stats else "—")
    cols[2].metric(
        f"Median pay ({pay.period})" if pay else "Median pay",
        short_money(pay.currency, pay.median) if pay else "Not enough data",
        help=f"From {len(pay.posting_ids) or pay.disclosed_count} disclosed salaries."
        if pay
        else None,
    )
    cols[3].metric(
        "Disclose pay",
        f"{pay.disclosure_share:.0%}" if pay else "—",
        help="Share of postings that state a salary. Adzuna's estimates are not counted.",
    )


def show_findings(brief, postings) -> None:
    by_id = {p.id: p for p in postings}
    picked = st.segmented_control(
        "Show",
        ["All", "Demand", "Compensation", "Skills"],
        default="All",
        label_visibility="collapsed",
    )
    shown = [i for i in brief.insights if picked in (None, "All") or i.dimension == picked.lower()]
    for insight in shown:
        with st.container(border=True):
            st.markdown(
                f'<span class="tms-chip">{esc(insight.dimension.capitalize())}</span>'
                f'<span class="tms-chip conf-{insight.confidence}" title="Confidence is set '
                f'by rules in code, from the evidence count.">'
                f"{CONFIDENCE_DOTS[insight.confidence]} {esc(insight.confidence)} confidence"
                f"</span>"
                f'<span class="tms-chip">{insight.evidence_count} postings</span>'
                f'<div class="tms-finding">{esc(insight.finding)}</div>',
                unsafe_allow_html=True,
            )
            evidence = [by_id[i] for i in insight.posting_ids if i in by_id]
            if evidence:
                with st.expander(f"See the {len(evidence)} postings behind this"):
                    st.markdown(_evidence_list(evidence), unsafe_allow_html=True)


def _evidence_list(postings, limit: int = 25) -> str:
    items = []
    for p in postings[:limit]:
        title = esc(p.title)
        link = f'<a href="{esc(p.url)}" target="_blank">{title}</a>' if p.url else title
        items.append(f"<li>{link} · {esc(p.company or 'employer not given')}</li>")
    more = (
        f'<div class="tms-note">and {len(postings) - limit} more in the Postings tab.</div>'
        if len(postings) > limit
        else ""
    )
    return f'<ul class="tms-evidence">{"".join(items)}</ul>{more}'


def _bars(data: pd.DataFrame, label: str, value: str, title: str, fmt: str) -> alt.Chart:
    """Horizontal bars in the accent colour, biggest first, with a hover highlight and
    a tooltip; grid and axes stay quiet so the bars carry the reading."""
    hover = alt.selection_point(on="pointerover", fields=[label], empty=False)
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, height={"band": 0.62}, color=ACCENT)
        .encode(
            y=alt.Y(f"{label}:N", sort="-x", title=None),
            x=alt.X(f"{value}:Q", title=title, axis=alt.Axis(format=fmt, tickCount=4)),
            opacity=alt.when(hover).then(alt.value(1.0)).otherwise(alt.value(0.78)),
            tooltip=[alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{value}:Q", format=fmt)],
        )
        .add_params(hover)
        .properties(height=max(34 * len(data), 120))
    )


def _style(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(background="transparent", font="IBM Plex Sans")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=MUTED,
            titleColor=MUTED,
            labelFontSize=12,
            titleFontSize=12,
            titleFontWeight="normal",
            gridColor=RULE,
            domain=False,
            ticks=False,
            labelLimit=240,
        )
        .configure_axisY(grid=False)
    )


def show_charts(stats) -> None:
    if not stats or not stats.relevant_postings:
        st.info("No postings to chart for this search.")
        return
    as_table = st.toggle("Show the numbers as tables", help="The same data, without charts.")
    left, right = st.columns(2, gap="large")
    fresh = pd.DataFrame(freshness_buckets(stats), columns=["Posted", "Share"])
    employers = pd.DataFrame(
        [(e.name, e.count) for e in stats.top_employers], columns=["Employer", "Postings"]
    )
    skills = pd.DataFrame(
        [(s.skill, s.count, s.share) for s in stats.skills[:10]],
        columns=["Skill", "Postings", "Share"],
    )
    with left:
        st.markdown(
            '<div class="tms-section">How fresh the postings are</div>', unsafe_allow_html=True
        )
        st.caption("Share of postings by age. Many new ones suggest active hiring.")
        if as_table:
            st.dataframe(fresh, hide_index=True, column_config=_pct("Share"))
        else:
            chart = (
                alt.Chart(fresh)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=ACCENT)
                .encode(
                    x=alt.X("Posted:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Share:Q", title="Share of postings", axis=alt.Axis(format="%")),
                    tooltip=["Posted:N", alt.Tooltip("Share:Q", format=".0%")],
                )
                .properties(height=240)
            )
            st.altair_chart(_style(chart), theme=None)
        st.markdown('<div class="tms-section">Skills asked for</div>', unsafe_allow_html=True)
        st.caption("Counts are floors: the API returns only the start of each description.")
        if skills.empty:
            st.info("No skills were named in the postings.")
        elif as_table:
            st.dataframe(skills, hide_index=True, column_config=_pct("Share"))
        else:
            st.altair_chart(_style(_bars(skills, "Skill", "Postings", "Postings", "d")), theme=None)
    with right:
        st.markdown('<div class="tms-section">Who is hiring most</div>', unsafe_allow_html=True)
        st.caption(f"Top employers out of {stats.distinct_employers} in total.")
        if employers.empty:
            st.info("No employer names were given.")
        elif as_table:
            st.dataframe(employers, hide_index=True)
        else:
            st.altair_chart(
                _style(_bars(employers, "Employer", "Postings", "Postings", "d")), theme=None
            )
        st.markdown('<div class="tms-section">Pay range</div>', unsafe_allow_html=True)
        salary_range(stats.salary)


def _pct(column: str) -> dict:
    return {column: st.column_config.NumberColumn(format="percent")}


def salary_range(pay) -> None:
    """The middle half of disclosed pay as a band, with the median marked. The track
    runs half a band-width past each end, so the band's width reads as a spread."""
    if pay is None:
        st.info("Too few postings disclose pay to give a range.")
        return
    spread = max(pay.p75 - pay.p25, 1.0)
    low, high = max(pay.p25 - spread / 2, 0), pay.p75 + spread / 2

    def at(value: float) -> float:
        return (value - low) / (high - low) * 100

    used = len(pay.posting_ids) or pay.disclosed_count
    removed = f", after removing {pay.outliers_removed} outlier" if pay.outliers_removed else ""
    st.caption(
        f"{pay.period.capitalize()} pay in {pay.currency}: the middle half of {used} disclosed "
        f"salaries{removed}."
    )
    st.markdown(
        f'<div class="tms-range"><div class="band" style="left:{at(pay.p25):.1f}%;'
        f'width:{at(pay.p75) - at(pay.p25):.1f}%"></div>'
        f'<div class="median" style="left:calc({at(pay.median):.1f}% - 1px)"></div>'
        f'<div class="tag" style="left:{at(pay.median):.1f}%">Median '
        f"{pay.median:,.0f}</div></div>"
        f'<div class="tms-range-ends"><span style="left:{at(pay.p25):.1f}%">'
        f"{pay.p25:,.0f}<br><small>25th percentile</small></span>"
        f'<span class="hi" style="left:{at(pay.p75):.1f}%">{pay.p75:,.0f}<br>'
        "<small>75th percentile</small></span></div>",
        unsafe_allow_html=True,
    )


def show_recommendations(brief, stats) -> None:
    rec = brief.recommendations
    band = rec.salary_band
    col1, col2 = st.columns(2)
    col1.markdown(
        f'<div class="tms-card"><div class="tms-tile-label">Job title</div>'
        f'<div class="tms-tile-value">{esc(rec.job_title)}</div></div>',
        unsafe_allow_html=True,
    )
    band_text = (
        f"{band.currency} {band.low:,.0f} – {band.high:,.0f}"
        if band
        else "Not enough disclosed pay"
    )
    band_note = f"{band.period}, middle 50% of disclosed pay" if band else ""
    col2.markdown(
        f'<div class="tms-card"><div class="tms-tile-label">Salary band</div>'
        f'<div class="tms-tile-value">{esc(band_text)}</div>'
        f'<div class="tms-note">{esc(band_note)}</div></div>',
        unsafe_allow_html=True,
    )
    counts = {s.skill: s.count for s in (stats.skills if stats else [])}
    skills = "".join(
        f'<span class="tms-skill" title="Asked for in {counts.get(s, 0)} postings">{esc(s)}</span>'
        for s in rec.lead_skills
    )
    st.markdown(
        '<div class="tms-card" style="margin-top:1rem"><div class="tms-tile-label">'
        f"Lead the ad with these skills</div><div>{skills or 'No skill was named in 2+ postings.'}"
        "</div></div>",
        unsafe_allow_html=True,
    )


def show_postings(brief, stats, postings, filtered) -> None:
    notes = brief.run_notes
    counts = removal_counts(filtered)
    line = removal_line(notes.postings_fetched, notes.postings_analysed, counts)
    st.markdown(f'<div class="tms-note">{esc(line)}</div>', unsafe_allow_html=True)
    analysed = posting_rows(postings, stats.posting_ids if stats else [])
    left_out = filtered_rows(filtered)
    labels = [f"Analysed ({len(analysed)})", f"Filtered out ({len(left_out)})"]
    view = st.segmented_control(
        "Which postings", labels, default=labels[0], label_visibility="collapsed"
    )
    if view == labels[1]:
        if not left_out:
            st.info("Every posting fetched was analysed.")
            return
        st.caption(
            "Fetched but not counted. Off-target titles and repeats would inflate demand "
            "and skew pay and skills, so every number leaves them out."
        )
        st.dataframe(
            pd.DataFrame(left_out),
            hide_index=True,
            column_config={
                "Title": st.column_config.TextColumn("Title", width="large"),
                "Link": st.column_config.LinkColumn("Link", display_text="Open", width="small"),
                "Detail": st.column_config.TextColumn("Detail", width="large"),
            },
        )
        return
    if not analysed:
        st.info("No postings to list.")
        return
    st.caption(
        "Every number in the brief is built on these postings, newest first. Use the "
        "search icon on the table to filter."
    )
    st.dataframe(
        pd.DataFrame(analysed),
        hide_index=True,
        column_config={
            # A plain number keeps the column sortable; "1 days ago" read badly.
            "Posted": st.column_config.NumberColumn("Days since posted", format="%d"),
            "Link": st.column_config.LinkColumn("Link", display_text="Open"),
        },
    )


def show_run_notes(brief) -> None:
    notes = brief.run_notes
    cols = st.columns(3)
    counts = removal_counts(st.session_state.get("filtered") or [])
    cols[0].metric(
        "Postings fetched",
        notes.postings_fetched,
        help=removal_line(notes.postings_fetched, notes.postings_analysed, counts)
        + " See the Postings tab for the list.",
    )
    cols[1].metric("Postings analysed", notes.postings_analysed)
    cols[2].metric("Search broadened", f"{notes.retries_used} of 2 times")
    if notes.questions_and_answers:
        st.markdown('<div class="tms-section">Questions asked</div>', unsafe_allow_html=True)
        for qa in notes.questions_and_answers:
            st.markdown(f"**{esc(qa.question)}**  \n{esc(qa.answer)}")
    if notes.assumptions:
        st.markdown('<div class="tms-section">Assumptions</div>', unsafe_allow_html=True)
        st.markdown("\n".join(f"- {esc(a)}" for a in notes.assumptions))
    if notes.errors:
        st.markdown(
            '<div class="tms-section">What went wrong, and what it did instead</div>',
            unsafe_allow_html=True,
        )
        for error in notes.errors:
            st.warning(error, icon=":material/info:")
    if st.session_state.get("log"):
        with st.expander("Steps taken"):
            st.markdown("\n".join(f"- {esc(line)}" for line in st.session_state.log))
    with st.expander("The full brief as Markdown"):
        st.markdown(to_markdown(brief))


def downloads(brief) -> None:
    st.divider()
    col1, col2, _ = st.columns([1, 1.2, 3])
    col1.download_button(
        "Download JSON",
        brief.model_dump_json(indent=2),
        file_name="brief.json",
        mime="application/json",
        icon=":material/data_object:",
    )
    col2.download_button(
        "Download Markdown",
        to_markdown(brief),
        file_name="brief.md",
        mime="text/markdown",
        icon=":material/description:",
    )


def main() -> None:
    pause = st.session_state.get("pause")
    brief = st.session_state.get("brief")
    masthead(current_step(pause, brief is not None))
    sidebar()
    settings = settings_or_stop()
    graph = get_graph()

    if pause and pause.get("kind") == "clarify":
        show_clarify(graph, settings, pause)
    elif pause and pause.get("kind") == "plan_review":
        show_plan_review(graph, settings, pause)
    elif brief is not None:
        show_brief(brief, st.session_state.get("stats"), st.session_state.get("postings") or [])
    else:
        show_request_form(graph, settings)


main()
