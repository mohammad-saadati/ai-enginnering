"""Report generation after HITL approval."""

from __future__ import annotations

import json
import logging

from research_engine.config import Settings, get_settings
from research_engine.schemas.models import FinalReport, GraphState, StateUpdate
from research_engine.structured_output import REPORT_SYSTEM, create_llm, enforce_structured_output

logger = logging.getLogger(__name__)


def report_node(state: GraphState, settings: Settings | None = None) -> StateUpdate:
    """LangGraph node: generate final structured report."""
    settings = settings or get_settings()
    llm = create_llm(settings, model=settings.report_model)

    context = {
        "query": state.user_query,
        "plan": state.plan.model_dump() if state.plan else None,
        "search_results": [r.model_dump(mode="json") for r in state.search_results],
        "critic": state.critic_output.model_dump() if state.critic_output else None,
        "hitl_feedback": state.hitl_feedback,
    }

    user_prompt = (
        f"Generate a comprehensive research report.\n\n"
        f"Context:\n{json.dumps(context, indent=2, default=str)}"
    )

    report = enforce_structured_output(llm, FinalReport, REPORT_SYSTEM, user_prompt)
    logger.info("Final report generated: %s", report.title)

    return {
        "final_report": report,
        "messages": state.messages + [{"role": "report", "content": report.model_dump_json()}],
    }
