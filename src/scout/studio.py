"""Entry point for LangGraph Studio (see langgraph.json).

The LangGraph server supplies its own checkpointer and store, so the graph is compiled
without them here; build_graph() is the one to use everywhere else.
"""

from __future__ import annotations

from scout.graph import graph_builder

graph = graph_builder().compile()
