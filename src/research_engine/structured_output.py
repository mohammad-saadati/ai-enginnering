"""Enforce structured JSON outputs from LLMs using Pydantic schemas."""

from __future__ import annotations

import json
import logging
from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from research_engine.config import Settings, get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

ANALYST_SYSTEM = """You are a Research Analyst. Break down user research queries into
actionable sub-tasks. Output ONLY valid JSON matching the required schema.
Be thorough but prioritize the most critical questions first."""

SEARCH_SYSTEM = """You are a Research Search Agent. Synthesize web search results and
retrieved document context into structured findings. Cite sources accurately.
Output ONLY valid JSON matching the required schema."""

CRITIC_SYSTEM = """You are a Research Critic and fact-checker. Validate claims against
provided evidence. Flag hallucinations, unsupported claims, and logical gaps.
Be rigorous but fair. Output ONLY valid JSON matching the required schema."""

REPORT_SYSTEM = """You are a Research Report Writer. Produce clear, well-structured
reports with citations. Output ONLY valid JSON matching the required schema."""


def create_llm(settings: Settings | None = None, model: str | None = None) -> BaseChatModel:
    """Factory for the configured LLM provider."""
    settings = settings or get_settings()
    model_name = model or settings.llm_model

    if settings.llm_provider == "gemini":
        if not settings.google_api_key:
            raise ValueError("GOOGLE_API_KEY is required when LLM_PROVIDER=gemini")
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=settings.google_api_key,
            temperature=0.2,
        )

    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
    return ChatOpenAI(
        model=model_name or "gpt-4o-mini",
        api_key=settings.openai_api_key,
        temperature=0.2,
    )


def enforce_structured_output(
    llm: BaseChatModel,
    schema: type[T],
    system_prompt: str,
    user_prompt: str,
    *,
    max_retries: int = 3,
) -> T:
    """Invoke LLM with structured output enforcement and retry on validation failure.

    Uses LangChain's with_structured_output when available; falls back to
    JSON schema injection + Pydantic validation.
    """
    structured_llm = llm.with_structured_output(schema)

    last_error: Exception | None = None
    prompt = user_prompt

    for attempt in range(max_retries):
        try:
            result = structured_llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=prompt),
                ]
            )
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            logger.warning("Structured output attempt %d failed: %s", attempt + 1, exc)
            prompt = (
                f"{user_prompt}\n\n"
                f"PREVIOUS ATTEMPT FAILED VALIDATION: {exc}\n"
                f"Respond with valid JSON matching this schema:\n"
                f"{json.dumps(schema.model_json_schema(), indent=2)}"
            )

    raise RuntimeError(
        f"Failed to get valid structured output after {max_retries} attempts"
    ) from last_error


async def aenforce_structured_output(
    llm: BaseChatModel,
    schema: type[T],
    system_prompt: str,
    user_prompt: str,
    *,
    max_retries: int = 3,
) -> T:
    """Async variant of enforce_structured_output."""
    structured_llm = llm.with_structured_output(schema)

    last_error: Exception | None = None
    prompt = user_prompt

    for attempt in range(max_retries):
        try:
            result = await structured_llm.ainvoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=prompt),
                ]
            )
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            logger.warning("Async structured output attempt %d failed: %s", attempt + 1, exc)
            prompt = (
                f"{user_prompt}\n\n"
                f"PREVIOUS ATTEMPT FAILED VALIDATION: {exc}\n"
                f"Respond with valid JSON matching this schema:\n"
                f"{json.dumps(schema.model_json_schema(), indent=2)}"
            )

    raise RuntimeError(
        f"Failed to get valid structured output after {max_retries} attempts"
    ) from last_error
