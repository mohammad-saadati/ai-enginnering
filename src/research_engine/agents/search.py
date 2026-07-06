"""Search Agent — fetches live web data and RAG context."""

from __future__ import annotations

import json
import logging

from research_engine.config import Settings, get_settings
from research_engine.rag.reranker import retrieve_and_rerank
from research_engine.schemas.models import GraphState, SearchAgentOutput, StateUpdate
from research_engine.structured_output import SEARCH_SYSTEM, create_llm, enforce_structured_output
from research_engine.tools.search_tools import web_search

logger = logging.getLogger(__name__)


def run_search(state: GraphState, settings: Settings | None = None) -> StateUpdate:
    """LangGraph node: execute searches for each plan task."""
    settings = settings or get_settings()

    if not state.plan:
        return {"error": "No analysis plan — analyst must run first"}

    llm = create_llm(settings)
    all_outputs: list[SearchAgentOutput] = []

    for task in sorted(state.plan.tasks, key=lambda t: t.priority):
        web_results = web_search(task.query, settings=settings)
        rag_docs = retrieve_and_rerank(task.query, settings=settings)
        rag_context = [doc.page_content for doc in rag_docs]

        user_prompt = f"""Task ID: {task.id}
Query: {task.query}
Rationale: {task.rationale}

WEB SEARCH RESULTS:
{json.dumps([r.model_dump() for r in web_results], indent=2)}

RAG DOCUMENT CONTEXT (re-ranked):
{json.dumps(rag_context, indent=2)}

Synthesize these into structured search output. Include all relevant web results."""

        output = enforce_structured_output(
            llm, SearchAgentOutput, SEARCH_SYSTEM, user_prompt
        )
        output.rag_context = rag_context
        all_outputs.append(output)
        logger.info("Search completed for task %s: %d results", task.id, len(output.results))

    return {
        "search_results": all_outputs,
        "messages": state.messages
        + [{"role": "search", "content": json.dumps([o.model_dump(mode="json") for o in all_outputs])}],
    }
