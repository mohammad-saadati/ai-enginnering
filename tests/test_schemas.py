"""Tests for the research engine."""

from research_engine.schemas.models import (
    AnalysisPlan,
    CriticOutput,
    CriticVerdict,
    FactCheck,
    GraphState,
    ResearchTask,
    SearchAgentOutput,
    SearchResult,
)
from research_engine.tools.search_tools import search_mock


def test_search_mock_returns_results():
    results = search_mock("test query", max_results=3)
    assert len(results) == 3
    assert all(r.source == "mock" for r in results)


def test_graph_state_defaults():
    state = GraphState(user_query="What is RAG?")
    assert state.iteration == 0
    assert state.plan is None
    assert state.search_results == []


def test_analysis_plan_schema():
    plan = AnalysisPlan(
        original_query="test",
        tasks=[ResearchTask(id="t1", query="sub query", priority=1, rationale="important")],
        key_questions=["q1"],
        success_criteria=["c1"],
    )
    assert len(plan.tasks) == 1
    assert plan.tasks[0].priority == 1


def test_critic_output_verdict():
    critic = CriticOutput(
        verdict=CriticVerdict.APPROVED,
        overall_confidence=0.9,
        fact_checks=[
            FactCheck(claim="RAG reduces hallucinations", verified=True, confidence=0.95, evidence="doc")
        ],
    )
    assert critic.verdict == CriticVerdict.APPROVED


def test_search_agent_output():
    output = SearchAgentOutput(
        task_id="t1",
        query="RAG benefits",
        results=[SearchResult(title="T", url="https://x.com", snippet="content")],
    )
    assert len(output.results) == 1
