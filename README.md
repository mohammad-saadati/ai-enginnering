# Autonomous Multi-Agent Research & Execution Engine

Production-grade, stateful AI system demonstrating **LangGraph cyclic orchestration**, **multi-agent collaboration**, **RAG with re-ranking**, **Human-in-the-Loop breakpoints**, and **LLM evaluation** (Ragas / Phoenix).

## Architecture

```mermaid
graph LR
    A[Analyst Agent] --> B[Search Agent]
    B --> C[Critic Agent]
    C -->|needs revision| A
    C -->|approved| D[HITL Breakpoint]
    D -->|approve| E[Report Generator]
    D -->|revise| A
    D -->|reject| F[END]
    E --> F
```

### Agents

| Agent | Role | Output Schema |
|-------|------|---------------|
| **Analyst** | Decomposes research queries into prioritized sub-tasks | `AnalysisPlan` |
| **Search** | Fetches live web data (Tavily/Serper) + RAG context | `SearchAgentOutput` |
| **Critic** | Validates facts, flags hallucinations, routes revision loops | `CriticOutput` |

### Key Design Decisions

- **Cyclic LangGraph** — Critic can loop back to Analyst for up to N iterations (configurable)
- **HITL Interrupt** — Execution pauses before final report generation for human approval
- **Structured Outputs** — All agent responses enforced via Pydantic + `with_structured_output`
- **RAG Pipeline** — Semantic chunking → ChromaDB → Cohere/BGE re-ranking
- **Evaluation** — Ragas Faithfulness + Answer Relevance on a golden test set

## Tech Stack

| Layer | Technology |
|-------|------------|
| Orchestration | LangGraph |
| LLM | Google Gemini 2.0 Flash/Pro, OpenAI (fallback) |
| Vector DB | ChromaDB |
| Re-ranker | Cohere API / BGE cross-encoder |
| Search | Tavily / Serper |
| Evaluation | Ragas, Arize Phoenix |
| Schemas | Pydantic v2 |

## Quick Start

### 1. Install

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -e ".[dev]"
```

### 2. Configure

```bash
cp .env.example .env
# Set at minimum: GOOGLE_API_KEY or OPENAI_API_KEY
# Optional: TAVILY_API_KEY for live search (falls back to mock)
```

### 3. Index Local Documents

```bash
research-engine index
```

### 4. Run Research

```bash
# Interactive (pauses at HITL breakpoint)
research-engine research "What are the benefits of RAG for enterprise AI?"

# Auto-approve for CI/evaluation
research-engine research "Compare LangGraph vs linear chains" --auto-approve -o report.json
```

### 5. Resume After HITL

```bash
research-engine resume <thread-id> --decision approve
research-engine resume <thread-id> --decision revise --feedback "Need more sources on evaluation"
```

### 6. Evaluate

```bash
research-engine evaluate
```

## Project Structure

```
src/research_engine/
├── agents/           # Analyst, Search, Critic node implementations
├── graph/            # LangGraph workflow with cyclic routing + HITL
├── rag/              # Ingestion, ChromaDB retrieval, re-ranking
├── schemas/          # Pydantic models (structured output contracts)
├── tools/            # Tavily/Serper web search
├── evaluation/       # Ragas metrics + Phoenix tracing
├── structured_output.py  # JSON schema enforcer with retry
├── config.py         # pydantic-settings configuration
└── main.py           # Typer CLI
```

## Resume Highlights

This project demonstrates skills the market values:

1. **Cyclic graph design** — Not a linear chain; conditional edges route between revise/HITL/report paths with iteration limits
2. **Stateful execution** — `MemorySaver` checkpointer enables pause/resume across HITL breakpoints
3. **Production RAG** — Semantic chunking + vector retrieval + cross-encoder re-ranking
4. **Evaluation-driven** — Ragas Faithfulness and Answer Relevance metrics with configurable thresholds
5. **Structured outputs** — Every agent boundary is a Pydantic schema, enabling reliable tool calling and API integration

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `gemini` | `gemini` or `openai` |
| `LLM_MODEL` | `gemini-2.0-flash` | Model for agent loops |
| `SEARCH_PROVIDER` | `tavily` | `tavily`, `serper`, or `mock` |
| `RERANKER_PROVIDER` | `bge` | `cohere` (API) or `bge` (local) |
| `MAX_RESEARCH_ITERATIONS` | `3` | Critic → Analyst loop limit |
| `CRITIC_CONFIDENCE_THRESHOLD` | `0.75` | Min confidence to proceed to HITL |

## Development

```bash
# Run tests
pytest

# Lint
ruff check src tests
```

## License

MIT
