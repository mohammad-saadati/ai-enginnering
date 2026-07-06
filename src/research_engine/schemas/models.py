"""Pydantic schemas for structured agent outputs and graph state."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ResearchTask(BaseModel):
    """Decomposed sub-task from the Analyst agent."""

    id: str
    query: str
    priority: int = Field(ge=1, le=5, description="1=highest priority")
    rationale: str


class AnalysisPlan(BaseModel):
    """Structured output from the Analyst agent."""

    original_query: str
    tasks: list[ResearchTask]
    key_questions: list[str]
    success_criteria: list[str]


class SearchResult(BaseModel):
    """Single web search hit."""

    title: str
    url: str
    snippet: str
    source: str = "web"


class SearchAgentOutput(BaseModel):
    """Structured output from the Search agent."""

    task_id: str
    query: str
    results: list[SearchResult]
    rag_context: list[str] = Field(default_factory=list)
    searched_at: datetime = Field(default_factory=datetime.utcnow)


class FactCheck(BaseModel):
    """Individual fact validation from the Critic."""

    claim: str
    verified: bool
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str
    source_url: str | None = None


class CriticVerdict(str, Enum):
    APPROVED = "approved"
    NEEDS_REVISION = "needs_revision"
    REJECTED = "rejected"


class CriticOutput(BaseModel):
    """Structured output from the Critic agent."""

    verdict: CriticVerdict
    overall_confidence: float = Field(ge=0.0, le=1.0)
    fact_checks: list[FactCheck]
    hallucination_flags: list[str] = Field(default_factory=list)
    revision_notes: str | None = None


class ReportSection(BaseModel):
    title: str
    content: str
    citations: list[str] = Field(default_factory=list)


class FinalReport(BaseModel):
    """Structured final research report."""

    title: str
    executive_summary: str
    sections: list[ReportSection]
    key_findings: list[str]
    limitations: list[str]
    generated_at: datetime = Field(default_factory=datetime.utcnow)


class HITLDecision(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    REVISE = "revise"


class GraphState(BaseModel):
    """Full LangGraph state — serialized between nodes."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    user_query: str
    iteration: int = 0
    plan: AnalysisPlan | None = None
    search_results: list[SearchAgentOutput] = Field(default_factory=list)
    critic_output: CriticOutput | None = None
    hitl_decision: HITLDecision = HITLDecision.PENDING
    hitl_feedback: str | None = None
    final_report: FinalReport | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None


# Type alias for partial state updates returned by graph nodes
StateUpdate = dict[str, Any]
