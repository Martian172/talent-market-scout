"""Live checks against the real services. Skipped unless run with: pytest -q -m live

Each test spends real quota (one Adzuna call, one or two LLM calls), so they stay few
and small. They catch what fixtures cannot: a changed API shape, a renamed model, or a
provider that no longer returns tool calls.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage

from scout import llm_calls
from scout.config import load_env, validate_env
from scout.nodes.search_agent import KICKOFF, TOOLS, system_prompt
from scout.schemas import SearchPlan
from scout.tools.adzuna import AdzunaClient

pytestmark = pytest.mark.live


@pytest.fixture(scope="module", autouse=True)
def env() -> None:
    load_env()
    validate_env()  # Fails with the missing variable's name if the keys are not set.


def test_adzuna_returns_postings() -> None:
    with AdzunaClient.from_env(max_calls=1) as client:
        result = client.search("gb", "nurse", "London", max_days_old=30, page=1)
    assert result.postings, "Adzuna returned no nurse postings in London"
    first = result.postings[0]
    assert first.id and first.title and first.created


def test_structured_output_parses_a_request() -> None:
    request = llm_calls.parse_request("Engineer, Texas")
    assert (request.role or "").casefold() == "engineer"
    assert "texas" in (request.location or "").casefold()


def test_the_model_decides_to_call_the_search_tool() -> None:
    plan = SearchPlan(
        title_variants=["data analyst"],
        where="Bangalore",
        country_code="in",
        max_days_old=30,
        target_postings=80,
        min_relevant=30,
    )
    state = {"search_plan": plan, "postings": [], "api_calls": 0, "messages": []}
    reply = llm_calls.search_step(system_prompt(plan, state, 20), [HumanMessage(KICKOFF)], TOOLS)
    assert reply.tool_calls, "the model answered in text instead of calling search_jobs"
    assert {call["name"] for call in reply.tool_calls} == {"search_jobs"}
