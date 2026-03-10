"""
LangGraph StateGraph construction — the brain of the coding agent.

Architecture (mirrors the blog-writer pattern):

  GENERATE PATH:
    START → router → [generate] → planner → architect → fan_out(coder_workers) → merger → runner → verifier ←→ fixer → finalizer → END

  ACTION PATH:
    START → router → [action] → action_agent → END

Key patterns used:
  - StateGraph with TypedDict state + annotated reducers
  - llm.with_structured_output() for routing, planning, task breakdown, error analysis
  - Send() fan-out for parallel coder workers (like blog writer's workers)
  - Subgraph for verify-fix loop
  - Conditional edges for routing and fix loop decisions
"""

import os

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from schemas import ProjectState
from nodes import (
    # Main nodes
    router_node,
    route_by_intent,
    planner_node,
    architect_node,
    coder_fanout,
    coder_worker,
    merger_node,
    runner_node,
    verifier_node,
    should_fix,
    fixer_node,
    finalizer_node,
    action_agent_node,
)


# ═══════════════════════════════════════════════════════════════════
# 1) Verify-Fix Subgraph (reusable loop)
# ═══════════════════════════════════════════════════════════════════
#
#   runner → verifier → [HEALTHY] → finalizer → END
#                     → [ERRORS]  → fixer → verifier (loop)
#

verify_fix_graph = StateGraph(ProjectState)
verify_fix_graph.add_node("runner", runner_node)
verify_fix_graph.add_node("verifier", verifier_node)
verify_fix_graph.add_node("fixer", fixer_node)
verify_fix_graph.add_node("finalizer", finalizer_node)

verify_fix_graph.add_edge(START, "runner")
verify_fix_graph.add_edge("runner", "verifier")
verify_fix_graph.add_conditional_edges(
    "verifier",
    should_fix,
    {"fix": "fixer", "done": "finalizer"},
)
verify_fix_graph.add_edge("fixer", "verifier")  # Loop back
verify_fix_graph.add_edge("finalizer", END)

verify_fix_subgraph = verify_fix_graph.compile()


# ═══════════════════════════════════════════════════════════════════
# 2) Main Graph
# ═══════════════════════════════════════════════════════════════════
#
#   START → router → [generate] → planner → architect → fan_out(coder_worker) → merger → verify_fix → END
#                  → [action]   → action_agent → END
#

graph = StateGraph(ProjectState)

# Add all nodes
graph.add_node("router", router_node)
graph.add_node("planner", planner_node)
graph.add_node("architect", architect_node)
graph.add_node("coder_worker", coder_worker)       # Fan-out target (receives Send payloads)
graph.add_node("merger", merger_node)
graph.add_node("verify_fix", verify_fix_subgraph)   # Subgraph: runner → verifier ↔ fixer → finalizer
graph.add_node("action_agent", action_agent_node)

# Entry point
graph.add_edge(START, "router")

# Router → conditional edge (like blog writer's route_next)
graph.add_conditional_edges(
    "router",
    route_by_intent,
    {"planner": "planner", "action_agent": "action_agent"},
)

# Generate path: planner → architect → fan_out → merger → verify_fix
graph.add_edge("planner", "architect")

# Fan-out: architect → Send() to multiple coder_workers (like blog writer's fanout)
graph.add_conditional_edges("architect", coder_fanout, ["coder_worker"])

# All workers merge into merger
graph.add_edge("coder_worker", "merger")

# Merger → verify-fix subgraph
graph.add_edge("merger", "verify_fix")

# Verify-fix subgraph → END
graph.add_edge("verify_fix", END)

# Action path → END
graph.add_edge("action_agent", END)

# ═══════════════════════════════════════════════════════════════════
# 3) Compile with checkpointing (enables resume, conversation memory)
# ═══════════════════════════════════════════════════════════════════

checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)
