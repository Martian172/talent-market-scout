"""Long-term memory: preferences saved after a run, read back by the next one."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path

import pytest
from fakes import PATCHED, FakeLLM
from langgraph.store.memory import InMemoryStore
from langgraph.store.sqlite import SqliteStore

from scout import llm_calls
from scout.cli import open_shared_store
from scout.graph import build_graph
from scout.nodes.intake import DEFAULT_USER_ID, _apply_preferences, filled_fields
from scout.nodes.save_memory import (
    PREFERENCES_KEY,
    forget_preferences,
    load_preferences,
    namespace,
)
from scout.schemas import HiringRequest


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    llm = FakeLLM()
    for name in PATCHED:
        monkeypatch.setattr(llm_calls, name, getattr(llm, name))
    return llm


def run(store, raw: str, user_id: str, request: HiringRequest | None = None) -> dict:
    """One full run (plan auto-approved) on a fresh thread, as a separate CLI run would be."""
    graph = build_graph(store=store)
    config = {"configurable": {"thread_id": uuid.uuid4().hex, "auto_approve_plan": True}}
    start: dict = {"raw_request": raw, "user_id": user_id}
    if request is not None:
        start["request"] = request  # As if a form had filled the fields in.
    result = graph.invoke(start, config)
    assert "brief" in result  # Every run ends with a brief.
    return result


def saved(store, user_id: str) -> dict:
    item = store.get(namespace(user_id), PREFERENCES_KEY)
    return dict(item.value) if item else {}


def test_a_second_run_takes_the_currency_from_memory(fake: FakeLLM) -> None:
    store = InMemoryStore()
    asked_in_usd = HiringRequest(role="Data Analyst", location="Bangalore", currency="USD")
    run(store, "Data Analyst, Bangalore, pay in USD", "ansh", asked_in_usd)
    assert saved(store, "ansh")["currency"] == "USD"

    second = run(store, "Data Analyst, Bangalore", "ansh")
    assert second["request"].currency == "USD"
    assert "Used your saved preference currency = 'USD'." in second["assumptions"]
    assert "currency" in second["defaulted_fields"]  # Came from memory, not the user.


def test_a_defaulted_currency_is_never_saved(fake: FakeLLM) -> None:
    store = InMemoryStore()
    first = run(store, "Data Analyst, Bangalore", "ansh")
    assert first["request"].currency == "INR"  # The local default...
    assert "currency" not in saved(store, "ansh")  # ...is not this user's preference.
    assert saved(store, "ansh")["country_code"] == "in"  # Bangalore was the user's own words.

    texas = run(store, "Software Engineer, Austin", "ansh")
    assert texas["request"].currency == "USD"  # Not rupees for a Texas search.


def test_memory_is_per_user(fake: FakeLLM) -> None:
    store = InMemoryStore()
    request = HiringRequest(role="Data Analyst", location="Bangalore", currency="USD")
    run(store, "Data Analyst, Bangalore", "ansh", request)
    other = run(store, "Data Analyst, Bangalore", "someone-else")
    assert other["request"].currency == "INR"


def test_preferences_survive_a_new_process(fake: FakeLLM, tmp_path: Path) -> None:
    """Each CLI run opens the SQLite file again; the second sees what the first saved."""
    path = str(tmp_path / "memory.sqlite")
    request = HiringRequest(role="Data Analyst", location="Bangalore", currency="USD")
    with SqliteStore.from_conn_string(path) as store:
        store.setup()
        run(store, "Data Analyst, Bangalore", "ansh", request)
    with SqliteStore.from_conn_string(path) as store:
        store.setup()
        assert saved(store, "ansh")["currency"] == "USD"
        assert run(store, "Data Analyst, Bangalore", "ansh")["request"].currency == "USD"


def test_runs_without_a_store_still_work(fake: FakeLLM) -> None:
    assert run(None, "Data Analyst, Bangalore", "ansh")["brief"].role == "Data Analyst"


def test_a_saved_country_never_overrides_the_place_asked_for() -> None:
    london = HiringRequest(role="Data Analyst", location="London")
    request, used = _apply_preferences(london, {"country_code": "in", "currency": "USD"})
    assert request.country_code is None and request.currency == "USD"
    assert used == ["Used your saved preference currency = 'USD'."]
    nowhere = HiringRequest(role="Data Analyst")
    assert _apply_preferences(nowhere, {"country_code": "in"})[0].country_code == "in"


def test_filled_fields_counts_the_users_own_location_as_theirs() -> None:
    before = HiringRequest(role="Data Analyst", location="Bangalore")
    after = before.model_copy(update={"country_code": "in", "currency": "INR"})
    assert filled_fields(before, after) == ["currency"]


# --- The web UI's store and anonymous runs --------------------------------------------------


def test_an_anonymous_run_is_never_remembered(fake: FakeLLM) -> None:
    """Every visitor without a memory code shares the anonymous id, so it must neither
    save nor read: otherwise one visitor would get another's currency."""
    store = InMemoryStore()
    in_usd = HiringRequest(role="Data Analyst", location="Bangalore", currency="USD")
    run(store, "Data Analyst, Bangalore, pay in USD", DEFAULT_USER_ID, in_usd)
    assert saved(store, DEFAULT_USER_ID) == {}

    store.put(namespace(DEFAULT_USER_ID), PREFERENCES_KEY, {"currency": "EUR"})
    second = run(store, "Data Analyst, Bangalore", DEFAULT_USER_ID)
    assert second["request"].currency == "INR"  # The local default, not "EUR".
    assert not any("saved preference" in a for a in second["assumptions"])


def test_the_shared_store_survives_a_restart_and_other_threads(tmp_path: Path) -> None:
    """The web UI keeps one store open for the server's life and Streamlit calls it
    from different threads; a new store on the same file is a restarted server."""
    path = tmp_path / "nested" / "memory.sqlite"
    first = open_shared_store(path)
    worker = threading.Thread(
        target=first.put, args=(namespace("code-abc"), PREFERENCES_KEY, {"currency": "USD"})
    )
    worker.start()
    worker.join()
    assert saved(first, "code-abc") == {"currency": "USD"}

    restarted = open_shared_store(path)
    assert saved(restarted, "code-abc") == {"currency": "USD"}


def test_load_and_forget_touch_only_one_user() -> None:
    store = InMemoryStore()
    assert load_preferences(store, "code-a") == {}  # Nothing saved yet.
    store.put(namespace("code-a"), PREFERENCES_KEY, {"currency": "USD"})
    store.put(namespace("code-b"), PREFERENCES_KEY, {"currency": "GBP"})
    assert load_preferences(store, "code-a") == {"currency": "USD"}

    forget_preferences(store, "code-a")
    assert load_preferences(store, "code-a") == {}
    assert load_preferences(store, "code-b") == {"currency": "GBP"}  # Untouched.
    forget_preferences(store, "code-a")  # Forgetting twice is harmless.
