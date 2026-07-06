"""Critic Agent — validates facts and detects hallucinations."""

from __future__ import annotations

import json
import logging

from research_engine.config import Settings, get_settings
from research_engine.schemas.models import CriticOutput, CriticVerdict, GraphState, StateUpdate
from research_engine.structured_output import CRITIC_SYSTEM, create_llm, enforce_structured_output

logger = logging.getLogger(__name__)


def run_critic(state: GraphState, settings: Settings | None = None) -> StateUpdate:
    """LangGraph node: fact-check search results against evidence."""
    settings = settings or get_settings()

    if not state.search_results:
        return {"error": "No search results to validate"}

    llm = create_llm(settings)

    evidence_bundle = {
        "plan": state.plan.model_dump() if state.plan else None,
        "search_results": [r.model_dump(mode="json") for r in state.search_results],
        "iteration": state.iteration,
    }

    user_prompt = f"""Original Query: {state.user_query}

EVIDENCE BUNDLE:
{json.dumps(evidence_bundle, indent=2, default=str)}

Validate all claims. Flag hallucinations. Determine if research is sufficient for a final report.
Confidence threshold for approval: {settings.critic_confidence_threshold}"""

    critic_output = enforce_structured_output(
        llm, CriticOutput, CRITIC_SYSTEM, user_prompt
    )

    logger.info(
        "Critic verdict: %s (confidence=%.2f)",
        critic_output.verdict.value,
        critic_output.overall_confidence,
    )

    return {
        "critic_output": critic_output,
        "messages": state.messages
        + [{"role": "critic", "content": critic_output.model_dump_json()}],
    }


def should_continue_research(state: GraphState, settings: Settings | None = None) -> str:
    """Conditional edge: loop back to analyst or proceed to HITL."""
    settings = settings or get_settings()

    if state.error:
        return "error"

    if not state.critic_output:
        return "revise"

    critic = state.critic_output

    if critic.verdict == CriticVerdict.APPROVED:
        if critic.overall_confidence >= settings.critic_confidence_threshold:
            return "hitl"

    if state.iteration >= settings.max_research_iterations:
        logger.warning("Max iterations reached — proceeding to HITL anyway")
        return "hitl"

    return "revise"
