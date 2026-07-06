"""LangGraph cyclic workflow with Human-in-the-Loop breakpoint."""

from __future__ import annotations

import json
import logging
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt

from research_engine.agents.analyst import run_analyst
from research_engine.agents.critic import run_critic, should_continue_research
from research_engine.agents.search import run_search
from research_engine.config import Settings, get_settings
from research_engine.schemas.models import (
    AnalysisPlan,
    CriticOutput,
    FinalReport,
    GraphState,
    HITLDecision,
    SearchAgentOutput,
)
from research_engine.structured_output import REPORT_SYSTEM, create_llm, enforce_structured_output

logger = logging.getLogger(__name__)


class WorkflowState(TypedDict, total=False):
    """LangGraph-compatible state dict."""

    user_query: str
    iteration: int
    plan: dict[str, Any] | None
    search_results: list[dict[str, Any]]
    critic_output: dict[str, Any] | None
    hitl_decision: str
    hitl_feedback: str | None
    final_report: dict[str, Any] | None
    messages: list[dict[str, Any]]
    error: str | None


def _to_graph_state(state: WorkflowState) -> GraphState:
    return GraphState(
        user_query=state.get("user_query", ""),
        iteration=state.get("iteration", 0),
        plan=AnalysisPlan.model_validate(state["plan"]) if state.get("plan") else None,
        search_results=[
            SearchAgentOutput.model_validate(r) for r in state.get("search_results", [])
        ],
        critic_output=(
            CriticOutput.model_validate(state["critic_output"])
            if state.get("critic_output")
            else None
        ),
        hitl_decision=HITLDecision(state.get("hitl_decision", "pending")),
        hitl_feedback=state.get("hitl_feedback"),
        final_report=(
            FinalReport.model_validate(state["final_report"])
            if state.get("final_report")
            else None
        ),
        messages=state.get("messages", []),
        error=state.get("error"),
    )


def _merge_update(state: WorkflowState, update: dict[str, Any]) -> WorkflowState:
    merged = {**state, **update}
    # Serialize Pydantic models to dicts for LangGraph
    for key in ("plan", "critic_output", "final_report"):
        if key in update and hasattr(update[key], "model_dump"):
            merged[key] = update[key].model_dump(mode="json")
    if "search_results" in update:
        merged["search_results"] = [
            r.model_dump(mode="json") if hasattr(r, "model_dump") else r
            for r in update["search_results"]
        ]
    return merged


def _analyst_node(state: WorkflowState, settings: Settings) -> WorkflowState:
    gs = _to_graph_state(state)
    update = run_analyst(gs, settings)
    return _merge_update(state, update)


def _search_node(state: WorkflowState, settings: Settings) -> WorkflowState:
    gs = _to_graph_state(state)
    update = run_search(gs, settings)
    return _merge_update(state, update)


def _critic_node(state: WorkflowState, settings: Settings) -> WorkflowState:
    gs = _to_graph_state(state)
    update = run_critic(gs, settings)
    return _merge_update(state, update)


def _hitl_node(state: WorkflowState) -> WorkflowState:
    """Human-in-the-Loop breakpoint — pauses for user approval."""
    gs = _to_graph_state(state)

    summary = {
        "query": gs.user_query,
        "iteration": gs.iteration,
        "plan_tasks": [t.model_dump() for t in gs.plan.tasks] if gs.plan else [],
        "search_count": len(gs.search_results),
        "critic_verdict": gs.critic_output.verdict.value if gs.critic_output else None,
        "critic_confidence": gs.critic_output.overall_confidence if gs.critic_output else None,
        "hallucination_flags": gs.critic_output.hallucination_flags if gs.critic_output else [],
    }

    # LangGraph interrupt — execution pauses here until resumed with user input
    user_response = interrupt(
        {
            "type": "hitl_approval",
            "message": "Review research findings before generating final report.",
            "summary": summary,
            "actions": ["approve", "reject", "revise"],
        }
    )

    raw_decision = (
        user_response.get("decision", "approve") if isinstance(user_response, dict) else "approve"
    )
    feedback = user_response.get("feedback") if isinstance(user_response, dict) else None

    decision_map = {
        "approve": HITLDecision.APPROVED.value,
        "approved": HITLDecision.APPROVED.value,
        "reject": HITLDecision.REJECTED.value,
        "rejected": HITLDecision.REJECTED.value,
        "revise": HITLDecision.REVISE.value,
    }
    decision = decision_map.get(raw_decision, HITLDecision.APPROVED.value)

    return {
        **state,
        "hitl_decision": decision,
        "hitl_feedback": feedback,
    }


def _report_node(state: WorkflowState, settings: Settings) -> WorkflowState:
    """Generate final structured report after HITL approval."""
    gs = _to_graph_state(state)

    if gs.hitl_decision == HITLDecision.REJECTED:
        return {**state, "error": "Research rejected by human reviewer"}

    if gs.hitl_decision == HITLDecision.REVISE:
        return {
            **state,
            "hitl_decision": HITLDecision.PENDING.value,
            "critic_output": None,
        }

    llm = create_llm(settings, model=settings.report_model)

    research_bundle = {
        "query": gs.user_query,
        "plan": gs.plan.model_dump() if gs.plan else None,
        "search_results": [r.model_dump(mode="json") for r in gs.search_results],
        "critic": gs.critic_output.model_dump() if gs.critic_output else None,
        "hitl_feedback": gs.hitl_feedback,
    }

    user_prompt = f"""Generate a comprehensive research report based on:

{json.dumps(research_bundle, indent=2, default=str)}

Include executive summary, detailed sections with citations, key findings, and limitations."""

    report = enforce_structured_output(llm, FinalReport, REPORT_SYSTEM, user_prompt)

    return _merge_update(
        state,
        {
            "final_report": report,
            "messages": gs.messages + [{"role": "report", "content": report.model_dump_json()}],
        },
    )


def _route_after_critic(state: WorkflowState, settings: Settings) -> str:
    gs = _to_graph_state(state)
    return should_continue_research(gs, settings)


def _route_after_hitl(state: WorkflowState) -> str:
    decision = state.get("hitl_decision", "pending")
    if decision in ("revise", HITLDecision.REVISE.value):
        return "revise"
    if decision in ("reject", "rejected", HITLDecision.REJECTED.value):
        return "end"
    return "report"


def build_research_graph(
    settings: Settings | None = None,
    *,
    checkpointer: MemorySaver | None = None,
):
    """Build the cyclic LangGraph research workflow.

    Graph topology:
        analyst → search → critic ─┬─→ analyst (revise loop)
                                    └─→ hitl → report → END
    """
    settings = settings or get_settings()
    checkpointer = checkpointer or MemorySaver()

    graph = StateGraph(WorkflowState)

    graph.add_node("analyst", lambda s: _analyst_node(s, settings))
    graph.add_node("search", lambda s: _search_node(s, settings))
    graph.add_node("critic", lambda s: _critic_node(s, settings))
    graph.add_node("hitl", _hitl_node)
    graph.add_node("report", lambda s: _report_node(s, settings))

    graph.set_entry_point("analyst")
    graph.add_edge("analyst", "search")
    graph.add_edge("search", "critic")

    graph.add_conditional_edges(
        "critic",
        lambda s: _route_after_critic(s, settings),
        {
            "revise": "analyst",
            "hitl": "hitl",
            "error": END,
        },
    )

    graph.add_conditional_edges(
        "hitl",
        _route_after_hitl,
        {
            "report": "report",
            "revise": "analyst",
            "end": END,
        },
    )

    graph.add_edge("report", END)

    return graph.compile(checkpointer=checkpointer, interrupt_before=[])


def run_research(
    query: str,
    *,
    thread_id: str = "default",
    settings: Settings | None = None,
    auto_approve: bool = False,
) -> dict[str, Any]:
    """Execute the full research workflow, handling HITL interrupts."""
    settings = settings or get_settings()
    app = build_research_graph(settings)
    config = {"configurable": {"thread_id": thread_id}}

    initial_state: WorkflowState = {
        "user_query": query,
        "iteration": 0,
        "search_results": [],
        "messages": [],
        "hitl_decision": HITLDecision.PENDING.value,
    }

    result = app.invoke(initial_state, config)

    # Handle HITL interrupt
    while True:
        snapshot = app.get_state(config)
        if not snapshot.next:
            break

        if auto_approve:
            result = app.invoke(
                Command(resume={"decision": "approve", "feedback": "Auto-approved for evaluation run"}),
                config,
            )
        else:
            # Return paused state for external HITL handling
            return {
                "status": "awaiting_approval",
                "thread_id": thread_id,
                "interrupt": snapshot.tasks,
                "state": result,
            }

    return {"status": "completed", "thread_id": thread_id, "state": result}


def resume_research(
    thread_id: str,
    decision: str,
    feedback: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Resume a paused workflow after human review."""
    settings = settings or get_settings()
    app = build_research_graph(settings)
    config = {"configurable": {"thread_id": thread_id}}

    result = app.invoke(
        Command(resume={"decision": decision, "feedback": feedback}),
        config,
    )

    snapshot = app.get_state(config)
    if snapshot.next:
        result = app.invoke(None, config)

    return {"status": "completed", "thread_id": thread_id, "state": result}
