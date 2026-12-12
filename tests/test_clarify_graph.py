"""The clarify pause, resume, follow-up round and plan review, with the LLM patched out."""

from __future__ import annotations

import uuid
from collections import Counter

import pytest
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout import cli, llm_calls
from scout.graph import build_graph, route_after_answers, route_after_assess
from scout.nodes.apply_answers import is_vague
from scout.nodes.ask_user import answers_from
from scout.nodes.assess import from_rules, rule_findings
from scout.schemas import ClarifyQuestion, ClarityAssessment, HiringRequest, SearchPlan

CLEAR = "Data Analyst, Bangalore"
VAGUE = "Engineer, Texas"


class FakeLLM:
    """Stands in for llm_calls. Deterministic, and counts every call."""

    def __init__(self) -> None:
        self.calls: Counter[str] = Counter()

    def parse_request(self, text: str) -> HiringRequest:
        self.calls["parse_request"] += 1
        role, _, location = text.partition(",")
        return HiringRequest(role=role.strip() or None, location=location.strip() or None)

    def assess_clarity(self, request: HiringRequest, findings=None) -> ClarityAssessment:
        self.calls["assess_clarity"] += 1
        return from_rules(rule_findings(request))

    def apply_answers(self, request, questions, answers, *, final_round=False):
        self.calls["apply_answers"] += 1
        updates, vague = {}, []
        for number, (question, answer) in enumerate(zip(questions, answers, strict=True), start=1):
            if answer.strip().lower() in {"", "not sure", "no idea"}:
                vague.append(number)
                answer = question.default if final_round else ""
            if not answer:
                continue
            if question.question.startswith("Which kind of"):
                updates["role"] = answer if " " in answer else f"{answer.title()} Engineer"
            elif question.question.startswith("All of"):
                updates["location"] = answer.removeprefix("All of ").strip()
        return request.model_copy(update=updates), vague

    def make_plan(self, request: HiringRequest) -> SearchPlan:
        self.calls["make_plan"] += 1
        return llm_calls.plan_from(request, [request.role or ""], request.location)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    llm = FakeLLM()
    for name in ("parse_request", "assess_clarity", "apply_answers", "make_plan"):
        monkeypatch.setattr(llm_calls, name, getattr(llm, name))
    return llm


def new_config(auto_approve: bool = True) -> dict:
    return {"configurable": {"thread_id": uuid.uuid4().hex, "auto_approve_plan": auto_approve}}


def payload(result: dict) -> dict:
    return result["__interrupt__"][0].value


# --- The clarify pause --------------------------------------------------------------------


def test_clear_request_never_interrupts(fake: FakeLLM) -> None:
    graph, config = build_graph(), new_config()
    result = graph.invoke({"raw_request": CLEAR}, config)
    assert "__interrupt__" not in result
    assert graph.get_state(config).next == ()
    assert result["search_plan"].country_code == "in"
    assert result.get("qa_log", []) == []
    assert fake.calls["apply_answers"] == 0


def test_vague_request_interrupts_with_one_to_three_questions(fake: FakeLLM) -> None:
    graph, config = build_graph(), new_config()
    result = graph.invoke({"raw_request": VAGUE}, config)
    asked = payload(result)
    assert asked["kind"] == "clarify"
    assert 1 <= len(asked["questions"]) <= 3
    assert set(asked["defaults"]) == set(asked["questions"])  # A default for each.
    assert any("engineer" in q.lower() for q in asked["questions"])
    assert any("Texas" in q for q in asked["questions"])


def test_paused_run_waits_at_ask_user(fake: FakeLLM) -> None:
    graph, config = build_graph(), new_config()
    graph.invoke({"raw_request": VAGUE}, config)
    assert graph.get_state(config).next == ("ask_user",)


def test_resume_on_same_thread_continues_with_answers(fake: FakeLLM) -> None:
    graph, config = build_graph(), new_config()
    graph.invoke({"raw_request": VAGUE}, config)
    result = graph.invoke(Command(resume={"answers": ["software", "Austin"]}), config)

    assert "__interrupt__" not in result
    assert [qa.answer for qa in result["qa_log"]] == ["software", "Austin"]
    assert all(qa.round == 1 and not qa.used_default for qa in result["qa_log"])
    assert result["request"].role == "Software Engineer"
    assert result["request"].location == "Austin"
    assert result["search_plan"].where == "Austin"
    assert graph.get_state(config).next == ()


def test_new_thread_does_not_see_the_paused_run(fake: FakeLLM) -> None:
    graph, config = build_graph(), new_config()
    graph.invoke({"raw_request": VAGUE}, config)
    assert graph.get_state(new_config()).values == {}


def test_vague_answer_gets_one_more_round_then_the_default(fake: FakeLLM) -> None:
    graph, config = build_graph(), new_config()
    graph.invoke({"raw_request": VAGUE}, config)

    second = graph.invoke(Command(resume={"answers": ["not sure", "Austin"]}), config)
    follow_up = payload(second)
    assert follow_up["round"] == 2
    assert len(follow_up["questions"]) == 1 and "engineer" in follow_up["questions"][0].lower()
    assert graph.get_state(config).values["request"].location == "Austin"  # Kept.

    final = graph.invoke(Command(resume={"answers": ["no idea"]}), config)
    assert "__interrupt__" not in final  # No third round.
    assert final["clarify_rounds"] == 2
    assert final["request"].role == "Software Engineer"  # The default.
    defaulted = [qa for qa in final["qa_log"] if qa.used_default]
    assert len(defaulted) == 1 and defaulted[0].answer == "Software Engineer"
    assert any("used the default" in a for a in final["assumptions"])


def test_llm_assessment_runs_once_and_never_on_resume(fake: FakeLLM) -> None:
    graph, config = build_graph(), new_config()
    graph.invoke({"raw_request": VAGUE}, config)
    graph.invoke(Command(resume={"answers": ["not sure", "Austin"]}), config)
    graph.invoke(Command(resume={"answers": ["no idea"]}), config)
    assert fake.calls["parse_request"] == 1
    assert fake.calls["assess_clarity"] == 1
    assert fake.calls["apply_answers"] == 2  # Once per answered round.
    assert fake.calls["make_plan"] == 1


# --- The plan review pause ----------------------------------------------------------------


def test_plan_review_pauses_and_approve_keeps_the_plan(fake: FakeLLM) -> None:
    graph, config = build_graph(), new_config(auto_approve=False)
    result = graph.invoke({"raw_request": CLEAR}, config)
    review = payload(result)
    assert review["kind"] == "plan_review"
    assert graph.get_state(config).next == ("review_plan",)
    proposed = review["plan"]

    done = graph.invoke(Command(resume={"action": "approve"}), config)
    assert done["search_plan"].model_dump(mode="json") == proposed


def test_plan_review_edit_replaces_the_plan(fake: FakeLLM) -> None:
    graph, config = build_graph(), new_config(auto_approve=False)
    graph.invoke({"raw_request": CLEAR}, config)
    edit = {"action": "edit", "plan": {"title_variants": ["bi analyst"], "max_days_old": 14}}
    done = graph.invoke(Command(resume=edit), config)
    assert done["search_plan"].title_variants == ["bi analyst"]
    assert done["search_plan"].max_days_old == 14
    assert done["search_plan"].country_code == "in"  # Unedited fields kept.
    assert any("edited by the user" in a for a in done["assumptions"])


def test_invalid_plan_edit_keeps_the_plan_and_records_why(fake: FakeLLM) -> None:
    graph, config = build_graph(), new_config(auto_approve=False)
    before = payload(graph.invoke({"raw_request": CLEAR}, config))["plan"]
    done = graph.invoke(Command(resume={"action": "edit", "plan": {"max_days_old": 0}}), config)
    assert done["search_plan"].model_dump(mode="json") == before
    assert any("edit rejected" in e for e in done["errors"])


def test_both_pauses_in_one_run(fake: FakeLLM) -> None:
    graph, config = build_graph(), new_config(auto_approve=False)
    first = graph.invoke({"raw_request": VAGUE}, config)
    assert payload(first)["kind"] == "clarify"
    second = graph.invoke(Command(resume={"answers": ["software", "Austin"]}), config)
    assert payload(second)["kind"] == "plan_review"
    third = graph.invoke(Command(resume={"action": "approve"}), config)
    assert "__interrupt__" not in third


# --- Fallbacks and memory -----------------------------------------------------------------


def _boom(*_args, **_kwargs):
    raise RuntimeError("model unavailable")


def test_llm_failures_fall_back_to_rules_and_are_recorded(
    fake: FakeLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("parse_request", "assess_clarity", "make_plan"):
        monkeypatch.setattr(llm_calls, name, _boom)
    graph, config = build_graph(), new_config()
    result = graph.invoke({"raw_request": VAGUE}, config)
    assert payload(result)["kind"] == "clarify"  # Rules alone still catch the ambiguity.
    state = graph.get_state(config).values
    assert state["request"].role == "Engineer" and state["request"].country_code == "us"
    assert any(e.startswith("intake:") for e in state["errors"])
    assert any(e.startswith("assess:") for e in state["errors"])

    done = graph.invoke(Command(resume={"answers": ["software", "Austin"]}), config)
    assert done["search_plan"].title_variants == ["software engineer"]
    assert any(e.startswith("plan:") for e in done["errors"])


def test_store_preferences_fill_only_empty_fields(fake: FakeLLM) -> None:
    store = InMemoryStore()
    store.put(("users", "u1"), "preferences", {"currency": "USD", "seniority": "senior"})
    graph, config = build_graph(store=store), new_config()
    result = graph.invoke({"raw_request": CLEAR, "user_id": "u1"}, config)
    assert result["request"].currency == "USD"
    assert result["request"].seniority == "senior"
    assert result["request"].country_code == "in"  # Not overwritten: it was known.
    assert sum("saved preference" in a for a in result["assumptions"]) == 2


def test_unsupported_country_is_asked_about(fake: FakeLLM) -> None:
    result = build_graph().invoke({"raw_request": "Nurse, Lagos"}, new_config())
    assert payload(result)["kind"] == "clarify"
    assert any("Lagos" in q for q in payload(result)["questions"])


# --- Routing and helpers ------------------------------------------------------------------


def test_routers() -> None:
    clear = ClarityAssessment(is_clear=True)
    unclear = ClarityAssessment(
        is_clear=False, questions=[ClarifyQuestion(question="Which city?", default="Austin")]
    )
    assert route_after_assess({"clarity": clear}) == "plan"
    assert route_after_assess({"clarity": unclear}) == "ask_user"
    assert route_after_answers({"clarity": clear}) == "plan"
    assert route_after_answers({"clarity": unclear}) == "ask_user"


@pytest.mark.parametrize(
    ("role", "location", "country", "expected"),
    [
        ("Data Analyst", "Bangalore", "in", 0),
        ("Engineer", "Texas", "us", 2),
        ("Engineer", "Austin", "us", 1),
        ("Software Engineer", "Texas, USA", "us", 1),
        ("Data Analyst", None, None, 1),
        (None, "Bangalore", "in", 1),
        ("Nurse", "Lagos", None, 1),
        ("Nurse", "Lagos", "ng", 1),
    ],
)
def test_rule_findings(role, location, country, expected) -> None:
    request = HiringRequest(role=role, location=location, country_code=country)
    assert len(rule_findings(request)) == expected


@pytest.mark.parametrize(
    ("answer", "vague"),
    [
        ("", True),
        ("Not sure.", True),
        ("I don't know", True),
        ("any", True),
        ("software", False),
        ("Austin", False),
    ],
)
def test_is_vague(answer: str, vague: bool) -> None:
    assert is_vague(answer) is vague


def test_answers_from_accepts_lists_dicts_and_gaps() -> None:
    questions = [
        ClarifyQuestion(question="Q1?", default="d1"),
        ClarifyQuestion(question="Q2?", default="d2"),
    ]
    assert answers_from({"answers": ["a"]}, questions) == ["a", ""]
    assert answers_from({"answers": {"Q2?": "b", "1": "a"}}, questions) == ["a", "b"]
    assert answers_from(["a", "b", "extra"], questions) == ["a", "b"]
    assert answers_from(None, questions) == ["", ""]


# --- The CLI ------------------------------------------------------------------------------


@pytest.fixture
def cli_env(fake: FakeLLM, monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    monkeypatch.setattr(cli, "load_env", lambda: None)  # Never read the real .env in tests.
    for name in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(name, "test")
    return fake


def test_cli_scripted_answers_resume_and_save(cli_env, tmp_path, capsys) -> None:
    out = tmp_path / "run"
    code = cli.main(
        [
            VAGUE,
            "--answers",
            '[{"answers": ["software", "Austin"]}, {"action": "approve"}]',
            "--out",
            str(out),
        ],
        input_fn=_no_input,
    )
    printed = capsys.readouterr().out
    assert code == 0
    assert "[paused: clarify]" in printed and "[paused: plan_review]" in printed
    assert "role='Software Engineer'" in printed
    assert (out / "run.json").exists() and "Austin" in (out / "questions.md").read_text("utf-8")


def test_cli_interactive_enter_uses_defaults(cli_env, capsys) -> None:
    replies = iter(["", "", ""])  # Enter for both questions, Enter to approve the plan.
    code = cli.main([VAGUE], input_fn=lambda _prompt: next(replies))
    printed = capsys.readouterr().out
    assert code == 0
    assert "using the default: Software Engineer" in printed
    assert "role='Software Engineer'" in printed


def test_cli_reports_missing_keys(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "load_env", lambda: None)
    for name in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert cli.main([CLEAR]) == 2
    assert "Setup problem" in capsys.readouterr().out


def _no_input(_prompt: str) -> str:
    raise AssertionError("scripted runs must not ask for input")
