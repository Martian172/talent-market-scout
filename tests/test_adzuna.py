"""Adzuna client and search_jobs tool, tested offline: respx stands in for the network."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest
import respx
from langchain_core.messages import ToolMessage

from scout.config import DESCRIPTION_MAX_CHARS
from scout.schemas import Posting
from scout.tools import adzuna
from scout.tools.adzuna import (
    CACHE_TTL_S,
    AdzunaClient,
    AdzunaHTTPError,
    AuthError,
    CallCapReached,
    UnsupportedCountry,
    country_for_location,
    currency_for,
    normalise,
    search_jobs,
)

FIXTURES = Path(__file__).parent / "fixtures"
SRC = Path(__file__).parent.parent / "src"
BASE = "https://api.adzuna.com/v1/api/jobs"
APP_ID, APP_KEY = "test-app-id-77", "test-secret-key-99"
SEARCH_PATH = re.compile(r"^/v1/api/jobs/[a-z]{2}/search/\d+$")


# --- Fixtures ----------------------------------------------------------------------------


@pytest.fixture
def sample() -> dict:
    return json.loads((FIXTURES / "adzuna_sample.json").read_text(encoding="utf-8"))


@pytest.fixture
def sleeps() -> list[float]:
    return []


@pytest.fixture
def client(tmp_path: Path, sleeps: list[float]):
    """A client with a temporary cache whose backoff records waits instead of sleeping."""
    with AdzunaClient(
        APP_ID, APP_KEY, cache_dir=tmp_path / "cache", max_calls=20, sleep=sleeps.append
    ) as made:
        yield made


@pytest.fixture
def api():
    with respx.mock(assert_all_called=False) as mock:
        yield mock


def call_tool(client: AdzunaClient, **args) -> ToolMessage:
    """Invoke the tool the way a ToolNode does, so the artifact comes back too."""
    call = {
        "type": "tool_call",
        "id": "call-1",
        "name": "search_jobs",
        "args": {"title": "data analyst", "country_code": "in", "location": "Bangalore", **args},
    }
    return search_jobs.invoke(call, config={"configurable": {"adzuna_client": client}})


# --- normalise ---------------------------------------------------------------------------


def test_normalise_cleans_html_and_reads_nested_fields(sample: dict) -> None:
    posting = normalise(sample["results"][0], source_query="data analyst")
    assert posting.id == "4400000001"
    assert posting.title == "Data Analyst & Reporting"
    assert "<" not in posting.description and "&" not in posting.description
    assert posting.company == "Acme Analytics"
    assert posting.location == "Bangalore, Karnataka"
    assert (posting.salary_min, posting.salary_max) == (600000.0, 900000.0)
    assert posting.salary_is_predicted is False
    assert posting.contract_type == "permanent"
    assert posting.url.endswith("/4400000001")
    assert posting.source_query == "data analyst"


def test_normalise_keeps_predicted_flag_and_stringifies_ids(sample: dict) -> None:
    posting = normalise(sample["results"][1])
    assert posting.id == "4400000002"  # Sent as a number, stored as text.
    assert posting.salary_is_predicted is True  # Sent as 1, not "1".


def test_normalise_tolerates_missing_company_and_salary(sample: dict) -> None:
    posting = normalise(sample["results"][2])
    assert posting.company is None
    assert posting.salary_min is None and posting.salary_max is None
    assert posting.salary_is_predicted is False
    assert posting.contract_type is None


def test_normalise_truncates_long_descriptions(sample: dict) -> None:
    raw = {**sample["results"][0], "description": "word " * 1000}
    description = normalise(raw).description
    assert len(description) <= DESCRIPTION_MAX_CHARS
    assert description.endswith("…")


@pytest.mark.parametrize(
    "change",
    [{"id": None}, {"id": ""}, {"title": "<strong></strong>"}, {"created": None}],
)
def test_normalise_rejects_postings_missing_key_fields(sample: dict, change: dict) -> None:
    with pytest.raises(ValueError):
        normalise({**sample["results"][0], **change})


def test_normalise_rejects_unreadable_dates(sample: dict) -> None:
    with pytest.raises(ValueError):
        normalise(sample["results"][3])


def test_search_normalises_a_page_and_counts_skipped(
    client: AdzunaClient, api: respx.MockRouter, sample: dict
) -> None:
    api.get(f"{BASE}/in/search/1").respond(200, json=sample)
    result = client.search("in", "data analyst", "Bangalore")
    assert [p.id for p in result.postings] == ["4400000001", "4400000002", "4400000003"]
    assert result.skipped == 1
    assert result.total_count == 132
    assert all(p.source_query == "data analyst" for p in result.postings)


# --- normalise on real recorded responses ------------------------------------------------

REAL_FIXTURES = [
    "adzuna_in_data_analyst_bangalore.json",  # Few salaries, all employer-given.
    "adzuna_us_software_engineer_austin.json",  # Salaries everywhere, most predicted.
]


@pytest.fixture(params=REAL_FIXTURES)
def real(request: pytest.FixtureRequest) -> dict:
    return json.loads((FIXTURES / request.param).read_text(encoding="utf-8"))


def _name(value: object) -> str | None:
    return " ".join(value["display_name"].split()) or None if isinstance(value, dict) else None


def test_real_fixture_every_posting_normalises(real: dict) -> None:
    postings = [normalise(raw, "q") for raw in real["results"]]
    assert postings
    assert [p.id for p in postings] == [str(raw["id"]) for raw in real["results"]]
    for p in postings:
        assert p.title and "<" not in p.title
        assert p.created.tzinfo is not None  # Adzuna dates are UTC ("...Z").
        assert len(p.description) <= DESCRIPTION_MAX_CHARS
        assert p.url.startswith("https://")


def test_real_fixture_keeps_predicted_flag_and_salaries(real: dict) -> None:
    for raw in real["results"]:
        posting = normalise(raw)
        assert posting.salary_is_predicted is (str(raw["salary_is_predicted"]) == "1")
        for key in ("salary_min", "salary_max"):
            expected = None if raw.get(key) is None else float(raw[key])
            assert getattr(posting, key) == expected


def test_real_fixture_reads_company_and_location(real: dict) -> None:
    for raw in real["results"]:
        posting = normalise(raw)
        assert posting.company == _name(raw.get("company"))
        assert posting.location == _name(raw.get("location"))


def test_real_fixture_search_reads_count_and_skips_nothing(
    client: AdzunaClient, api: respx.MockRouter, real: dict
) -> None:
    api.get(url__regex=rf"{BASE}/[a-z]{{2}}/search/1").respond(200, json=real)
    result = client.search("in", "data analyst")
    assert result.skipped == 0
    assert len(result.postings) == len(real["results"])
    assert result.total_count == real["count"]


def test_real_fixtures_cover_both_predicted_and_employer_salaries() -> None:
    """Guards the fixtures themselves: salary tests need both kinds to mean anything."""
    flags = {
        str(raw["salary_is_predicted"])
        for name in REAL_FIXTURES
        for raw in json.loads((FIXTURES / name).read_text(encoding="utf-8"))["results"]
    }
    assert flags == {"0", "1"}


# --- The request itself ------------------------------------------------------------------


def test_request_uses_only_the_search_endpoint_with_expected_params(
    client: AdzunaClient, api: respx.MockRouter, sample: dict
) -> None:
    route = api.get(f"{BASE}/us/search/2").respond(200, json=sample)
    client.search("US", " software engineer ", "Austin", max_days_old=14, page=2)
    request = route.calls.last.request
    assert SEARCH_PATH.match(request.url.path)
    params = request.url.params
    assert params["what"] == "software engineer"
    assert params["where"] == "Austin"
    assert params["max_days_old"] == "14"
    assert params["results_per_page"] == "50"
    assert params["app_id"] == APP_ID


def test_no_where_param_when_location_is_empty(
    client: AdzunaClient, api: respx.MockRouter, sample: dict
) -> None:
    route = api.get(f"{BASE}/in/search/1").respond(200, json=sample)
    client.search("in", "data analyst", "  ")
    assert "where" not in route.calls.last.request.url.params


def test_source_only_references_the_search_endpoint() -> None:
    """The same check as grepping src/ for api.adzuna.com: no analytics endpoints."""
    for path in SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"api\.adzuna\.com\S*", text):
            assert match.group().startswith("api.adzuna.com/v1/api/jobs/{country}/search/"), (
                f"{path.name}: {match.group()}"
            )


def test_unsupported_country_sends_no_request(client: AdzunaClient, api: respx.MockRouter) -> None:
    route = api.get(url__regex=r".*")
    with pytest.raises(UnsupportedCountry):
        client.search("ng", "nurse", "Lagos")
    assert route.call_count == 0


# --- Retries and errors ------------------------------------------------------------------


def test_429_then_200_succeeds_after_one_backoff(
    client: AdzunaClient, api: respx.MockRouter, sample: dict, sleeps: list[float]
) -> None:
    route = api.get(f"{BASE}/in/search/1")
    route.side_effect = [httpx.Response(429), httpx.Response(200, json=sample)]
    result = client.search("in", "data analyst", "Bangalore")
    assert len(result.postings) == 3
    assert route.call_count == 2
    assert sleeps == [1.0]
    assert client.calls_made == 2  # Retries spend quota too, so they are counted.


def test_5xx_retries_three_times_then_fails_without_leaking_the_key(
    client: AdzunaClient, api: respx.MockRouter, sleeps: list[float]
) -> None:
    route = api.get(f"{BASE}/in/search/1").respond(503)
    with pytest.raises(AdzunaHTTPError) as caught:
        client.search("in", "data analyst", "Bangalore")
    assert route.call_count == 3
    assert sleeps == [1.0, 2.0]
    assert "503" in str(caught.value)
    assert APP_KEY not in str(caught.value) and APP_ID not in str(caught.value)


def test_timeout_gives_an_error_summary_and_empty_artifact(
    client: AdzunaClient, api: respx.MockRouter
) -> None:
    route = api.get(f"{BASE}/in/search/1")
    route.side_effect = httpx.ConnectTimeout("timed out")
    message = call_tool(client)
    assert message.content.startswith("ERROR:")
    assert "timed out" in message.content
    assert message.artifact == []
    assert route.call_count == 3
    assert APP_KEY not in message.content


def test_network_error_is_retried_then_reported(
    client: AdzunaClient, api: respx.MockRouter
) -> None:
    route = api.get(f"{BASE}/in/search/1")
    route.side_effect = httpx.ConnectError("connection refused")
    message = call_tool(client)
    assert message.content.startswith("ERROR:")
    assert route.call_count == 3


@pytest.mark.parametrize("status", [401, 403])
def test_auth_error_stops_with_no_retry(
    client: AdzunaClient, api: respx.MockRouter, sleeps: list[float], status: int
) -> None:
    route = api.get(f"{BASE}/in/search/1").respond(status)
    with pytest.raises(AuthError, match="ADZUNA_APP_KEY"):
        client.search("in", "data analyst", "Bangalore")
    assert route.call_count == 1
    assert sleeps == []


def test_auth_error_tells_the_model_to_stop(client: AdzunaClient, api: respx.MockRouter) -> None:
    api.get(f"{BASE}/in/search/1").respond(401)
    message = call_tool(client)
    assert message.content.startswith("ERROR:")
    assert "Stop searching" in message.content
    assert message.artifact == {"stop": "auth"}  # The typed signal routing reads.


def test_other_4xx_is_not_retried(client: AdzunaClient, api: respx.MockRouter) -> None:
    route = api.get(f"{BASE}/in/search/1").respond(400)
    with pytest.raises(AdzunaHTTPError, match="400"):
        client.search("in", "data analyst", "Bangalore")
    assert route.call_count == 1


def test_non_json_response_is_an_error(client: AdzunaClient, api: respx.MockRouter) -> None:
    api.get(f"{BASE}/in/search/1").respond(200, text="<html>maintenance</html>")
    with pytest.raises(AdzunaHTTPError, match="not JSON"):
        client.search("in", "data analyst", "Bangalore")


# --- The per-run call cap ----------------------------------------------------------------


def test_call_cap_stops_calls(tmp_path: Path, api: respx.MockRouter, sample: dict) -> None:
    route = api.get(url__regex=rf"{BASE}/in/search/\d+").respond(200, json=sample)
    with AdzunaClient(APP_ID, APP_KEY, cache_dir=tmp_path, max_calls=2) as capped:
        capped.search("in", "data analyst", page=1)
        capped.search("in", "data analyst", page=2)
        with pytest.raises(CallCapReached):
            capped.search("in", "data analyst", page=3)
        message = call_tool(capped, page=4)
    assert route.call_count == 2
    assert (
        message.content.startswith("ERROR:") and "use the postings already found" in message.content
    )
    assert message.artifact == {"stop": "budget"}


def test_call_cap_also_stops_retries(tmp_path: Path, api: respx.MockRouter) -> None:
    route = api.get(f"{BASE}/in/search/1").respond(429)
    with AdzunaClient(APP_ID, APP_KEY, cache_dir=tmp_path, max_calls=1, sleep=lambda _: None) as c:
        with pytest.raises(CallCapReached):
            c.search("in", "data analyst")
    assert route.call_count == 1


# --- The disk cache ----------------------------------------------------------------------


def test_cache_hit_makes_no_http_request(
    client: AdzunaClient, api: respx.MockRouter, sample: dict
) -> None:
    route = api.get(f"{BASE}/in/search/1").respond(200, json=sample)
    first = client.search("in", "data analyst", "Bangalore")
    second = client.search("in", "Data Analyst", "bangalore")  # Case does not matter.
    assert route.call_count == 1
    assert client.calls_made == 1  # Cache hits are free.
    assert (first.from_cache, second.from_cache) == (False, True)
    assert [p.id for p in second.postings] == [p.id for p in first.postings]


def test_expired_cache_is_fetched_again(
    tmp_path: Path, api: respx.MockRouter, sample: dict
) -> None:
    now = [1_000_000.0]
    route = api.get(f"{BASE}/in/search/1").respond(200, json=sample)
    with AdzunaClient(APP_ID, APP_KEY, cache_dir=tmp_path, clock=lambda: now[0]) as c:
        c.search("in", "data analyst")
        now[0] += CACHE_TTL_S + 1
        assert c.search("in", "data analyst").from_cache is False
    assert route.call_count == 2


def test_corrupt_cache_file_is_treated_as_a_miss(
    client: AdzunaClient, api: respx.MockRouter, sample: dict
) -> None:
    route = api.get(f"{BASE}/in/search/1").respond(200, json=sample)
    client.search("in", "data analyst")
    for path in client.cache_dir.glob("*.json"):
        path.write_text("{not json", encoding="utf-8")
    assert len(client.search("in", "data analyst").postings) == 3
    assert route.call_count == 2


def test_cache_files_never_hold_credentials(
    client: AdzunaClient, api: respx.MockRouter, sample: dict
) -> None:
    api.get(f"{BASE}/in/search/1").respond(200, json=sample)
    client.search("in", "data analyst", "Bangalore")
    files = list(client.cache_dir.glob("*.json"))
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert APP_KEY not in text and APP_ID not in text


def test_credentials_echoed_by_adzuna_are_scrubbed(
    client: AdzunaClient, api: respx.MockRouter, sample: dict
) -> None:
    """Adzuna puts the app_id into redirect_url; it must not reach postings or the cache."""
    echoed = json.loads(json.dumps(sample))
    for raw in echoed["results"]:
        raw["redirect_url"] = f"https://www.adzuna.in/land/ad/1?utm_source={APP_ID}&k={APP_KEY}"
    api.get(f"{BASE}/in/search/1").respond(200, json=echoed)
    result = client.search("in", "data analyst")
    for posting in result.postings:
        assert APP_ID not in posting.url and APP_KEY not in posting.url
        assert "utm_source=***" in posting.url
    for path in client.cache_dir.glob("*.json"):
        text = path.read_text(encoding="utf-8")
        assert APP_ID not in text and APP_KEY not in text


def test_scrubbing_never_touches_field_names(
    tmp_path: Path, api: respx.MockRouter, sample: dict
) -> None:
    """A credential that happens to equal a field name ("id") must not rename the field."""
    api.get(f"{BASE}/in/search/1").respond(200, json=sample)
    with AdzunaClient("id", "key", cache_dir=tmp_path, sleep=lambda _: None) as short:
        result = short.search("in", "data analyst")
    assert result.skipped == 1  # Only the posting with the bad date, as without scrubbing.
    assert [p.id for p in result.postings] == ["4400000001", "4400000002", "4400000003"]


def test_failed_requests_are_not_cached(client: AdzunaClient, api: respx.MockRouter) -> None:
    api.get(f"{BASE}/in/search/1").respond(503)
    with pytest.raises(AdzunaHTTPError):
        client.search("in", "data analyst")
    assert not list(client.cache_dir.glob("*.json"))


# --- The tool ----------------------------------------------------------------------------


def test_tool_returns_summary_and_postings_artifact(
    client: AdzunaClient, api: respx.MockRouter, sample: dict
) -> None:
    api.get(f"{BASE}/in/search/1").respond(200, json=sample)
    message = call_tool(client)
    assert isinstance(message, ToolMessage)
    assert message.content.startswith("3 postings for 'data analyst' in Bangalore (in), page 1")
    assert "132 total matches" in message.content
    assert "1 skipped as malformed" in message.content
    assert "More pages available (next: page 2)" in message.content
    assert "Data Analyst & Reporting" in message.content
    assert all(isinstance(p, Posting) for p in message.artifact)
    assert len(message.artifact) == 3


def test_tool_hides_config_from_the_model() -> None:
    properties = search_jobs.tool_call_schema.model_json_schema()["properties"]
    assert set(properties) == {"title", "country_code", "location", "max_days_old", "page"}
    assert all(spec.get("description") for spec in properties.values())


def test_tool_reports_unsupported_country(client: AdzunaClient, api: respx.MockRouter) -> None:
    route = api.get(url__regex=r".*")
    message = call_tool(client, country_code="ng", location="Lagos")
    assert message.content.startswith("ERROR:") and "ng" in message.content
    assert route.call_count == 0
    assert message.artifact == {"stop": "unsupported_country"}


def test_tool_without_keys_returns_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adzuna, "_default_client", None)
    for name in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    message = search_jobs.invoke(
        {
            "type": "tool_call",
            "id": "call-1",
            "name": "search_jobs",
            "args": {"title": "data analyst", "country_code": "in"},
        }
    )
    assert message.content.startswith("ERROR: the jobs API is not configured")
    assert message.artifact == {"stop": "config"}  # Broadening cannot fix missing keys.


# --- Location helpers --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("location", "code"),
    [
        ("Bangalore", "in"),
        ("Bengaluru, Karnataka, India", "in"),
        ("New Delhi", "in"),
        ("Austin, TX", "us"),
        ("Texas", "us"),
        ("Paris, Texas", "us"),  # A US state beats a city name.
        ("Indianapolis, Indiana", "us"),  # "Indiana" must not match "India".
        ("London, England", "gb"),
        ("Toronto", "ca"),
        ("Lagos, Nigeria", None),
        ("Remote", None),
        ("", None),
        (None, None),
    ],
)
def test_country_for_location(location: str | None, code: str | None) -> None:
    assert country_for_location(location) == code


def test_currency_for_supported_and_unsupported() -> None:
    assert currency_for("IN") == "INR"
    assert currency_for("us") == "USD"
    assert currency_for("ng") is None
    assert currency_for(None) is None
