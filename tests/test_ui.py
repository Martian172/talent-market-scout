"""The web UI: the pure functions in scout.ui, and the Streamlit page driven end to end
with Streamlit's AppTest (LLM faked, jobs API served by respx)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import respx
import streamlit as st
from fakes import PATCHED, STOP, CountingIterator, FakeLLM, FakeToolModel, tool_call
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from scout import config as scout_config
from scout import llm_calls
from scout.cli import open_shared_store
from scout.config import MEMORY_PATH
from scout.nodes.save_memory import PREFERENCES_KEY, load_preferences, namespace
from scout.schemas import FilteredPosting, MarketStats, Posting
from scout.ui import (
    check_code,
    clarify_resume,
    current_step,
    describe_preferences,
    filtered_rows,
    form_request,
    freshness_buckets,
    is_memory_code,
    memory_choice,
    memory_user_id,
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

APP = str(Path(__file__).parent.parent / "app" / "streamlit_app.py")
FIXTURES = Path(__file__).parent / "fixtures"
PLAN = {
    "title_variants": ["software engineer"],
    "where": "Austin",
    "country_code": "us",
    "max_days_old": 30,
    "target_postings": 80,
    "min_relevant": 30,
}


# --- Form to request ----------------------------------------------------------------------


def test_form_fields_become_a_request() -> None:
    request, problem = form_request("Data Analyst", " Bangalore ", "senior", "", "usd")
    assert problem is None
    assert (request.role, request.location, request.seniority, request.currency) == (
        "Data Analyst",
        "Bangalore",
        "senior",
        "USD",
    )
    assert request.work_mode is None


def test_a_missing_role_is_refused() -> None:
    assert form_request("  ", "Pune") == (None, "Enter the role you are hiring for.")


def test_a_bad_currency_names_the_field() -> None:
    request, problem = form_request("Nurse", "London", currency="pounds")
    assert request is None and problem.startswith("currency")


def test_raw_request_joins_what_was_given() -> None:
    assert raw_request("Nurse", "London") == "Nurse, London"
    assert raw_request("Nurse", "") == "Nurse"


# --- Resume values ------------------------------------------------------------------------


CLARIFY = {
    "kind": "clarify",
    "round": 1,
    "questions": ["Which kind of engineer?", "All of Texas, or one city?"],
    "defaults": {
        "Which kind of engineer?": "Software Engineer",
        "All of Texas, or one city?": "All of Texas",
    },
}


def test_typed_answers_are_sent_in_order() -> None:
    assert clarify_resume(CLARIFY, ["civil", "Austin"]) == {"answers": ["civil", "Austin"]}


def test_an_empty_box_sends_the_suggestion() -> None:
    assert clarify_resume(CLARIFY, ["", "  "]) == {"answers": ["Software Engineer", "All of Texas"]}


def test_approve_ignores_the_edit_boxes() -> None:
    assert plan_resume(PLAN, approve=True, titles="x") == {"action": "approve"}


def test_only_changed_plan_fields_are_sent() -> None:
    resume = plan_resume(
        PLAN,
        approve=False,
        titles="software engineer, backend engineer",
        where="Austin",
        max_days_old=30,
    )
    assert resume == {
        "action": "edit",
        "plan": {"title_variants": ["software engineer", "backend engineer"]},
    }


def test_an_empty_where_searches_the_whole_country() -> None:
    resume = plan_resume(PLAN, approve=False, titles="software engineer", where="", max_days_old=45)
    assert resume == {"action": "edit", "plan": {"where": None, "max_days_old": 45}}


def test_an_edit_with_no_changes_is_an_approval() -> None:
    assert plan_resume(
        PLAN, approve=False, titles="software engineer", where="Austin", max_days_old=30
    ) == {"action": "approve"}


def test_pending_pause_reads_the_interrupt_payload() -> None:
    paused = SimpleNamespace(interrupts=(SimpleNamespace(value=CLARIFY),))
    assert pending_pause(paused) == CLARIFY
    assert pending_pause(SimpleNamespace(interrupts=())) is None


def test_progress_lines() -> None:
    assert progress_line("broaden", {"fetch_attempt": 1}).endswith("(retry 1)")
    assert "2 issues noted" in progress_line("write_brief", {"errors": ["a", "b"]})
    assert progress_line("tools", {}) is None  # Not worth a line.


# --- Shaping the finished run for the page ------------------------------------------------


def test_the_step_follows_the_pause() -> None:
    assert current_step(None, has_brief=False) == 0
    assert current_step({"kind": "clarify"}, has_brief=False) == 1
    assert current_step({"kind": "plan_review"}, has_brief=False) == 2
    assert current_step(None, has_brief=True) == 3


def test_freshness_bands_do_not_double_count() -> None:
    stats = MarketStats(
        relevant_postings=10,
        share_last_7_days=0.3,
        share_last_14_days=0.7,
        share_last_30_days=0.9,
        share_older_than_30_days=0.1,
        distinct_employers=5,
    )
    bands = dict(freshness_buckets(stats))
    assert bands == pytest.approx(
        {"0–7 days": 0.3, "8–14 days": 0.4, "15–30 days": 0.2, "Over 30 days": 0.1}
    )
    assert sum(bands.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("value", "text"),
    [(1_275_000, "INR 1.27M"), (169_050, "INR 169K"), (4_500, "INR 4,500")],
)
def test_short_money(value: float, text: str) -> None:
    assert short_money("INR", value) == text


def test_posting_rows_are_newest_first_and_hide_estimated_pay() -> None:
    now = datetime(2026, 12, 13, tzinfo=UTC)

    def posting(pid: str, days: int, **extra) -> Posting:
        return Posting(id=pid, title=f"Analyst {pid}", created=now - timedelta(days=days), **extra)

    postings = [
        posting("a", 9, company="Acme", salary_min=100, salary_max=120),
        posting("b", 2, salary_min=90, salary_max=90, salary_is_predicted=True),
        posting("c", 5, url="https://example.com/c"),
    ]
    rows = posting_rows(postings, ["a", "b", "c", "missing"], now=now)
    assert [r["Posted"] for r in rows] == [2, 5, 9]
    assert rows[0]["Pay as posted"] == "—"  # Adzuna's estimate is not disclosed pay.
    assert rows[2]["Pay as posted"] == "100 – 120"
    assert rows[2]["Employer"] == "Acme" and rows[0]["Employer"] == "Not given"
    assert rows[1]["Link"] == "https://example.com/c"


def _left_out(pid: str, reason: str) -> FilteredPosting:
    posting = Posting(id=pid, title=f"Job {pid}", created=datetime(2026, 12, 1, tzinfo=UTC))
    return FilteredPosting(posting=posting, reason=reason, detail=f"why {pid}")


def test_the_gap_between_fetched_and_analysed_is_explained() -> None:
    filtered = [
        _left_out("a", "duplicate"),
        _left_out("b", "off_target_title"),
        _left_out("c", "off_target_title"),
        _left_out("d", "model_off_target"),
    ]
    counts = removal_counts(filtered)
    assert list(counts.items()) == [
        ("off_target_title", 2),
        ("duplicate", 1),
        ("model_off_target", 1),
    ]  # In the order the checks run.
    assert removal_line(100, 96, counts) == (
        "100 fetched, 96 analysed. Left out: 2 postings with a different job title, "
        "1 duplicate, 1 posting the model judged a different role."
    )
    assert removal_line(50, 50, {}) == "50 fetched, 50 analysed. Nothing was left out."
    # A gap the record does not cover is stated, never hidden.
    assert removal_line(100, 91, {}) == "100 fetched, 91 analysed. Left out: 9 not itemised."


def test_filtered_rows_group_by_reason_and_keep_the_detail() -> None:
    rows = filtered_rows([_left_out("a", "duplicate"), _left_out("b", "off_target_title")])
    assert [r["Why left out"] for r in rows] == ["Different job title", "Duplicate"]
    assert rows[1]["Detail"] == "why a" and rows[1]["Employer"] == "Not given"


# --- Memory codes ---------------------------------------------------------------------------


def test_a_new_memory_code_has_the_shape_and_is_random() -> None:
    codes = {new_memory_code() for _ in range(50)}
    assert len(codes) == 50
    assert all(is_memory_code(code) for code in codes)
    assert not any(c in code[6:] for code in codes for c in "01lo")  # No look-alikes.


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        ("scout-7fk3-q9p2", True),
        ("  SCOUT-7FK3-Q9P2 ", True),  # Case and spaces from copy-paste are fine.
        ("scout-7fk3", False),
        ("ansh", False),
        ("scout-7fk3-q9p0", False),  # 0 is never in a code.
        ("", False),
    ],
)
def test_is_memory_code(text: str, ok: bool) -> None:
    assert is_memory_code(text) is ok


def test_the_store_key_is_a_stable_hash_that_hides_the_code() -> None:
    key = memory_user_id("scout-7fk3-q9p2")
    assert key == memory_user_id(" SCOUT-7fk3-q9p2")
    assert key != memory_user_id("scout-7fk3-q9p3")
    assert key.startswith("code-") and "7fk3" not in key


def test_memory_choice_covers_every_case() -> None:
    # A valid code: its hash, and it becomes the session's code.
    user, code, problem = memory_choice("scout-7fk3-q9p2", remember=False, session_code=None)
    assert (user, code, problem) == (memory_user_id("scout-7fk3-q9p2"), "scout-7fk3-q9p2", None)
    # Something that is not a code: an error, never a silent anonymous run.
    user, code, problem = memory_choice("ansh", remember=True, session_code=None)
    assert code is None and problem == "A memory code looks like scout-abcd-efgh."
    # Remember with no code: a new one, or this session's one.
    user, code, _ = memory_choice("", remember=True, session_code=None)
    assert is_memory_code(code) and user == memory_user_id(code)
    assert memory_choice("", remember=True, session_code=code)[1] == code
    # Neither: anonymous, which is never remembered.
    assert memory_choice(" ", remember=False, session_code=None) == ("anonymous", None, None)


def test_describe_preferences_reads_well_in_a_fixed_order() -> None:
    prefs = {"seniority": "senior", "country_code": "in", "currency": "usd"}
    assert describe_preferences(prefs) == [
        ("Currency", "USD"),
        ("Country", "India"),
        ("Seniority", "Senior"),
    ]
    assert describe_preferences({"country_code": "xx", "currency": ""}) == [("Country", "XX")]
    assert describe_preferences({}) == []


def test_check_code() -> None:
    assert check_code(" SCOUT-7fk3-q9p2 ") == (memory_user_id("scout-7fk3-q9p2"), None)
    assert check_code("ansh") == (None, "A memory code looks like scout-abcd-efgh.")
    assert check_code("  ") == (None, "Paste your memory code first.")


# --- The page, end to end -----------------------------------------------------------------


@pytest.fixture
def page(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The real app with faked LLM calls, a scripted search model and mocked Adzuna.
    It runs in a temporary folder, so the client's relative .cache/adzuna is a fresh
    one: no real cached response can stand in for the mock, and nothing is written."""
    monkeypatch.chdir(tmp_path)
    # The app caches one graph (and its stores) per process; clear it so each test gets
    # a fresh one, with its memory file in this test's folder.
    st.cache_resource.clear()
    fake = FakeLLM()
    for name in PATCHED:
        if name != "search_step":
            monkeypatch.setattr(llm_calls, name, getattr(fake, name))
    feed = CountingIterator(
        [AIMessage(content="", tool_calls=[tool_call("software engineer")]), STOP]
    )
    model = FakeToolModel(messages=feed)
    monkeypatch.setattr(llm_calls, "tool_model", lambda tools: model.bind_tools(tools))
    monkeypatch.setattr(scout_config, "load_env", lambda *a, **k: None)  # Never read .env.
    for name, value in {
        "ADZUNA_APP_ID": "test-app-id-77",
        "ADZUNA_APP_KEY": "test-secret-key-99",
        "GOOGLE_API_KEY": "test-google",
    }.items():
        monkeypatch.setenv(name, value)
    austin = json.loads((FIXTURES / "adzuna_us_software_engineer_austin.json").read_text("utf-8"))
    with respx.mock(assert_all_called=False) as api:
        route = api.get(url__regex=r"https://api.adzuna.com/v1/api/jobs/us/search/\d+").respond(
            200, json=austin
        )
        at = AppTest.from_file(APP, default_timeout=60)
        at.route = route  # So a test can check the mocked API was really called.
        yield at


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def test_the_page_runs_engineer_texas_through_both_pauses(page: AppTest) -> None:
    at = page.run()
    assert not at.exception
    at.text_input[0].input("Engineer")
    at.text_input[1].input("Texas")
    _button(at, "Scout the market").click()
    at.run()

    # Pause 1: the clarify questions.
    assert at.subheader[0].value == "A few details first"
    at.text_input[0].input("software")
    at.text_input[1].input("Austin")
    _button(at, "Continue").click()
    at.run()

    # Pause 2: the search plan.
    assert at.subheader[0].value == "Review the search plan"
    _button(at, "Approve and search").click()
    at.run()

    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Hiring outlook" in text and "Software Engineer" in text
    assert {b.label for b in at.get("download_button")} == {"Download JSON", "Download Markdown"}
    # The Postings tab explains the gap between fetched and analysed.
    assert any(" fetched, " in m.value and " analysed." in m.value for m in at.markdown)
    assert page.route.call_count == 1


def test_missing_keys_show_a_setup_message(page: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ADZUNA_APP_ID")
    at = page.run()
    assert at.error and "ADZUNA_APP_ID" in at.error[0].value


def test_remember_shows_a_code_and_saves_to_the_sqlite_file(page: AppTest) -> None:
    at = page.run()
    at.text_input[0].input("Data Analyst")
    at.text_input[1].input("Austin")
    next(c for c in at.checkbox if c.label == "Remember my preferences").check()
    next(t for t in at.toggle if t.label.startswith("Let me review")).set_value(False)
    _button(at, "Scout the market").click()
    at.run()

    assert not at.exception
    codes = [c.value for c in at.code]
    assert len(codes) == 1 and is_memory_code(codes[0])
    assert at.session_state["memory_code"] == codes[0]
    # The app's store is the SQLite file, in this test's temporary folder.
    assert (Path.cwd() / MEMORY_PATH).is_file()


def _check(at: AppTest, code: str) -> AppTest:
    next(t for t in at.text_input if t.label == "Memory code").input(code)
    _button(at, "Check").click()
    return at.run()


def test_check_and_forget_saved_preferences_without_a_search(page: AppTest) -> None:
    code = "scout-7fk3-q9p2"
    store = open_shared_store(Path(MEMORY_PATH))  # The same file the app opens.
    store.put(
        namespace(memory_user_id(code)),
        PREFERENCES_KEY,
        {"currency": "USD", "country_code": "in", "seniority": "senior"},
    )
    at = _check(page.run(), code)

    assert not at.exception
    shown = " ".join(m.value for m in at.markdown)
    assert "Currency <b>USD</b>" in shown and "Country <b>India</b>" in shown
    assert "Seniority <b>Senior</b>" in shown
    assert load_preferences(store, memory_user_id(code))  # Checking changes nothing.

    _button(at, "Forget these preferences").click()
    at.run()
    assert [s.value for s in at.success] == ["Forgotten. Runs with this code now start fresh."]
    assert load_preferences(store, memory_user_id(code)) == {}
    assert page.route.call_count == 0  # No search ran.

    _check(at, code)
    assert any(i.value.startswith("Nothing saved for this code yet") for i in at.info)


def test_checking_something_that_is_not_a_code_says_so(page: AppTest) -> None:
    at = _check(page.run(), "ansh")
    assert [e.value for e in at.error] == ["A memory code looks like scout-abcd-efgh."]


def test_get_a_code_fills_the_box_and_shows_the_code_to_copy(page: AppTest) -> None:
    at = page.run()
    _button(at, "Get a code").click()
    at.run()

    assert not at.exception
    code = at.session_state["memory_input"]
    assert is_memory_code(code) and at.session_state["memory_code"] == code
    assert [c.value for c in at.code] == [code]  # Shown once, with a copy button.
    assert next(c for c in at.checkbox if c.label == "Remember my preferences").value
    assert page.route.call_count == 0  # Nothing searched, nothing stored yet.


def test_the_examples_sit_under_the_form_and_fill_it_in(page: AppTest) -> None:
    at = page.run()
    _button(at, "Engineer · Texas").click()
    at.run()
    assert at.text_input[0].value == "Engineer" and at.text_input[1].value == "Texas"


def test_changed_agent_code_is_reloaded_without_a_reboot(page) -> None:
    """Streamlit Cloud pulls a push into the running server. A changed file under
    src/scout must make the app import fresh modules, not keep the old ones."""
    import os
    import sys

    page.run()
    original = {n: m for n, m in sys.modules.items() if n == "scout" or n.startswith("scout.")}
    target = Path(__file__).resolve().parents[1] / "src" / "scout" / "render.py"
    stat = target.stat()
    try:
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        page.run()
        assert sys.modules["scout.render"] is not original["scout.render"]
        assert not page.exception
    finally:
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        # Put the original modules back, so later tests keep their patches and fakes.
        for name in [n for n in sys.modules if n == "scout" or n.startswith("scout.")]:
            del sys.modules[name]
        sys.modules.update(original)
        st.cache_resource.clear()
