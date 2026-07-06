"""Web search tools: Tavily, Serper, and mock fallback."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from research_engine.config import Settings, get_settings
from research_engine.schemas.models import SearchResult

logger = logging.getLogger(__name__)


def search_tavily(query: str, *, max_results: int = 5, api_key: str) -> list[SearchResult]:
    from tavily import TavilyClient

    client = TavilyClient(api_key=api_key)
    response = client.search(query=query, max_results=max_results, include_answer=False)

    return [
        SearchResult(
            title=r.get("title", ""),
            url=r.get("url", ""),
            snippet=r.get("content", ""),
            source="tavily",
        )
        for r in response.get("results", [])
    ]


def search_serper(query: str, *, max_results: int = 5, api_key: str) -> list[SearchResult]:
    with httpx.Client(timeout=30.0) as client:
        response = client.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            json={"q": query, "num": max_results},
        )
        response.raise_for_status()
        data = response.json()

    organic = data.get("organic", [])[:max_results]
    return [
        SearchResult(
            title=r.get("title", ""),
            url=r.get("link", ""),
            snippet=r.get("snippet", ""),
            source="serper",
        )
        for r in organic
    ]


def search_mock(query: str, *, max_results: int = 5) -> list[SearchResult]:
    """Deterministic mock results for offline development."""
    return [
        SearchResult(
            title=f"Mock Result {i + 1} for: {query[:50]}",
            url=f"https://example.com/result/{i + 1}",
            snippet=(
                f"This is simulated search content about '{query}'. "
                f"Result {i + 1} provides context for development and testing."
            ),
            source="mock",
        )
        for i in range(min(max_results, 3))
    ]


def web_search(
    query: str,
    *,
    max_results: int = 5,
    settings: Settings | None = None,
) -> list[SearchResult]:
    """Execute web search using configured provider with graceful fallback."""
    settings = settings or get_settings()
    provider = settings.search_provider

    try:
        if provider == "tavily" and settings.tavily_api_key:
            return search_tavily(query, max_results=max_results, api_key=settings.tavily_api_key)
        if provider == "serper" and settings.serper_api_key:
            return search_serper(query, max_results=max_results, api_key=settings.serper_api_key)
        if settings.tavily_api_key:
            return search_tavily(query, max_results=max_results, api_key=settings.tavily_api_key)
        if settings.serper_api_key:
            return search_serper(query, max_results=max_results, api_key=settings.serper_api_key)
    except Exception as exc:
        logger.error("Search provider %s failed: %s — falling back to mock", provider, exc)

    logger.warning("No search API key configured — using mock search")
    return search_mock(query, max_results=max_results)
