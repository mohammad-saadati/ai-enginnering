"""Analyst Agent — decomposes research queries into actionable sub-tasks."""

from __future__ import annotations

import json
import logging

from research_engine.config import Settings, get_settings
from research_engine.schemas.models import AnalysisPlan, GraphState, StateUpdate
from research_engine.structured_output import ANALYST_SYSTEM, create_llm, enforce_structured_output

logger = logging.getLogger(__name__)


def run_analyst(state: GraphState, settings: Settings | None = None) -> StateUpdate:
    """LangGraph node: break down user query into a structured research plan."""
    settings = settings or get_settings()
    llm = create_llm(settings)

    revision_context = ""
    if state.critic_output and state.critic_output.revision_notes:
        revision_context = (
            f"\n\nPREVIOUS CRITIC FEEDBACK (iteration {state.iteration}):\n"
            f"{state.critic_output.revision_notes}\n"
            f"Hallucination flags: {state.critic_output.hallucination_flags}"
        )

    user_prompt = f"""Research Query: {state.user_query}
Current Iteration: {state.iteration + 1}
{revision_context}

Decompose this into 2-5 prioritized research sub-tasks with clear success criteria."""

    plan = enforce_structured_output(llm, AnalysisPlan, ANALYST_SYSTEM, user_prompt)

    logger.info("Analyst created plan with %d tasks", len(plan.tasks))

    return {
        "plan": plan,
        "iteration": state.iteration + 1,
        "messages": state.messages
        + [{"role": "analyst", "content": plan.model_dump_json()}],
    }
