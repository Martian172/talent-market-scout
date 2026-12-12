"""build_graph(): the nodes, the edges, and the two routing decisions made so far.

    START -> intake -> assess --route_after_assess--+-> plan        (clear)
                                                    +-> ask_user    (unclear)
             ask_user -> apply_answers --route_after_answers--+-> ask_user (vague, once)
                                                              +-> plan
             plan -> review_plan -> END   (fetching is added in Phase 5)

Routing lives in the graph as conditional edges, not inside nodes, so the decisions are
visible in the graph picture and testable on their own.
"""

from __future__ import annotations

from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore

from scout.nodes.apply_answers import apply_answers
from scout.nodes.ask_user import ask_user
from scout.nodes.assess import assess
from scout.nodes.intake import intake
from scout.nodes.plan import plan
from scout.nodes.review_plan import review_plan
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


def make_checkpointer() -> MemorySaver:
    """In-memory checkpoints that may restore our own Pydantic models (see state.py)."""
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_ALLOWLIST))


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None, store: BaseStore | None = None
) -> CompiledStateGraph:
    """Compile the graph. A checkpointer is always attached: without one, interrupt()
    could not pause and a run could not resume on its thread_id."""
    builder = StateGraph(ScoutState)
    builder.add_node("intake", intake)
    builder.add_node("assess", assess)
    builder.add_node("ask_user", ask_user)
    builder.add_node("apply_answers", apply_answers)
    builder.add_node("plan", plan)
    builder.add_node("review_plan", review_plan)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess")
    builder.add_conditional_edges("assess", route_after_assess, ["plan", "ask_user"])
    builder.add_edge("ask_user", "apply_answers")
    builder.add_conditional_edges("apply_answers", route_after_answers, ["plan", "ask_user"])
    builder.add_edge("plan", "review_plan")
    builder.add_edge("review_plan", END)

    return builder.compile(checkpointer=checkpointer or make_checkpointer(), store=store)
