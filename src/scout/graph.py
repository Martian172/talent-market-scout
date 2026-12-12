"""build_graph(): the nodes, the edges, and the routing decisions.

    START -> intake -> assess --route_after_assess--+-> plan        (clear)
                                                    +-> ask_user    (unclear)
             ask_user -> apply_answers --route_after_answers--+-> ask_user (vague, once)
                                                              +-> plan
             plan -> review_plan -> search_agent --route_after_search--+-> tools
                                                                       +-> coverage
             tools (ToolNode) -> collect -> search_agent        (the tool-calling loop)
             coverage --route_after_coverage--+-> broaden -> search_agent  (max 2 retries)
                                              +-> analyse
             analyse --route_to_batches--+-> Send(analyse_batch) x N  (parallel, max_concurrency)
                                         +-> aggregate  (no postings to read)
             analyse_batch -> aggregate -> write_brief -> save_memory -> END

Routing lives in the graph as conditional edges, not inside nodes, so the decisions are
visible in the graph picture and testable on their own.
"""

from __future__ import annotations

from math import ceil
from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.store.base import BaseStore
from langgraph.types import Send

from scout.config import BATCH_SIZE, BATCH_THRESHOLD, DESCRIPTION_MAX_CHARS, MAX_BROADEN_RETRIES
from scout.nodes.aggregate import aggregate
from scout.nodes.analyse_batch import BatchInput, analyse_batch
from scout.nodes.apply_answers import apply_answers
from scout.nodes.ask_user import ask_user
from scout.nodes.assess import assess
from scout.nodes.broaden import broaden
from scout.nodes.collect import collect
from scout.nodes.coverage import coverage, search_blocked
from scout.nodes.intake import intake
from scout.nodes.plan import plan
from scout.nodes.review_plan import review_plan
from scout.nodes.save_memory import save_memory
from scout.nodes.search_agent import TOOLS, search_agent
from scout.nodes.write_brief import write_brief
from scout.state import CHECKPOINT_ALLOWLIST, ScoutState


def route_after_assess(state: ScoutState) -> Literal["plan", "ask_user"]:
    """Decision 1, "Request clear?": skip the pause when there is nothing to ask."""
    clarity = state.get("clarity")
    if clarity is None or clarity.is_clear or not clarity.questions:
        return "plan"
    return "ask_user"


def route_after_answers(state: ScoutState) -> Literal["plan", "ask_user"]:
    """After answers: ask again only if apply_answers left questions open (one follow-up
    round at most, enforced there by MAX_CLARIFY_ROUNDS)."""
    return route_after_assess(state)


def route_after_search(state: ScoutState) -> Literal["tools", "coverage"]:
    """The standard tools_condition: run the tool calls the model asked for, or, when it
    asked for none (or search_agent stopped without asking), check coverage."""
    if not state.get("messages"):
        return "coverage"
    return "tools" if tools_condition(state) == "tools" else "coverage"


def route_after_coverage(state: ScoutState) -> Literal["analyse", "broaden"]:
    """Decision 2, "Enough postings?": broaden at most MAX_BROADEN_RETRIES times, then
    continue with what we have. An error no search can fix (bad key, budget used up)
    goes straight on, because broadening would only repeat it."""
    if state.get("coverage_ok") or state.get("search_plan") is None:
        return "analyse"
    if search_blocked(state):
        return "analyse"
    if state.get("fetch_attempt", 0) < MAX_BROADEN_RETRIES:
        return "broaden"
    return "analyse"


def route_to_batches(state: ScoutState) -> list[Send] | Literal["aggregate"]:
    """Fan out: one Send per batch, so batches run in parallel (up to max_concurrency).

    Up to BATCH_THRESHOLD postings fit in one call; above it, batches of BATCH_SIZE keep
    each call inside the batch model's context. With no postings there is nothing for the
    model to read, so go straight to aggregate.
    """
    postings = state.get("postings") or []
    if not postings:
        return "aggregate"
    size = len(postings) if len(postings) <= BATCH_THRESHOLD else BATCH_SIZE
    count = ceil(len(postings) / size)
    request = state.get("request")
    role = (request.role if request else None) or "the requested role"
    return [
        Send(
            "analyse_batch",
            BatchInput(
                batch_index=index + 1,
                batch_count=count,
                role=role,
                items=[
                    {
                        "id": p.id,
                        "title": p.title,
                        "description": p.description[:DESCRIPTION_MAX_CHARS],
                    }
                    for p in postings[index * size : (index + 1) * size]
                ],
            ),
        )
        for index in range(count)
    ]


def analyse(state: ScoutState) -> dict:
    """A named step for "analyse": it changes nothing, but gives the fan-out its own
    starting point, so the graph shows route_after_coverage as the decision it is and
    route_to_batches as a separate fan-out."""
    return {}


def make_checkpointer() -> MemorySaver:
    """In-memory checkpoints that may restore our own Pydantic models (see state.py)."""
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_ALLOWLIST))


def graph_builder() -> StateGraph:
    """The nodes and edges, not yet compiled. build_graph adds the checkpointer and Store;
    LangGraph Studio (scout.studio) compiles it bare, because the server brings its own."""
    builder = StateGraph(ScoutState)
    builder.add_node("intake", intake)
    builder.add_node("assess", assess)
    builder.add_node("ask_user", ask_user)
    builder.add_node("apply_answers", apply_answers)
    builder.add_node("plan", plan)
    builder.add_node("review_plan", review_plan)
    builder.add_node("search_agent", search_agent)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_node("collect", collect)
    builder.add_node("coverage", coverage)
    builder.add_node("broaden", broaden)
    builder.add_node("analyse", analyse)
    builder.add_node("analyse_batch", analyse_batch)
    builder.add_node("aggregate", aggregate)
    builder.add_node("write_brief", write_brief)
    builder.add_node("save_memory", save_memory)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess")
    builder.add_conditional_edges("assess", route_after_assess, ["plan", "ask_user"])
    builder.add_edge("ask_user", "apply_answers")
    builder.add_conditional_edges("apply_answers", route_after_answers, ["plan", "ask_user"])
    builder.add_edge("plan", "review_plan")
    builder.add_edge("review_plan", "search_agent")
    builder.add_conditional_edges("search_agent", route_after_search, ["tools", "coverage"])
    builder.add_edge("tools", "collect")
    builder.add_edge("collect", "search_agent")
    builder.add_conditional_edges("coverage", route_after_coverage, ["broaden", "analyse"])
    builder.add_conditional_edges("analyse", route_to_batches, ["analyse_batch", "aggregate"])
    builder.add_edge("broaden", "search_agent")
    builder.add_edge("analyse_batch", "aggregate")
    builder.add_edge("aggregate", "write_brief")
    builder.add_edge("write_brief", "save_memory")
    builder.add_edge("save_memory", END)

    return builder


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None, store: BaseStore | None = None
) -> CompiledStateGraph:
    """Compile the graph. A checkpointer is always attached: without one, interrupt()
    could not pause and a run could not resume on its thread_id."""
    return graph_builder().compile(checkpointer=checkpointer or make_checkpointer(), store=store)
