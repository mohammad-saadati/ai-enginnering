"""CLI entry point for the Research Engine."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from research_engine.config import get_settings
from research_engine.evaluation.metrics import run_ragas_evaluation
from research_engine.graph.workflow import resume_research, run_research
from research_engine.rag.retriever import index_documents

app = typer.Typer(
    name="research-engine",
    help="Autonomous Multi-Agent Research & Execution Engine",
    no_args_is_help=True,
)
console = Console()


@app.command()
def research(
    query: str = typer.Argument(..., help="Research question to investigate"),
    thread_id: str = typer.Option(None, "--thread-id", help="Conversation thread ID"),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Skip HITL prompt"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Save report JSON to file"),
):
    """Run the multi-agent research workflow."""
    settings = get_settings()
    thread_id = thread_id or str(uuid.uuid4())[:8]

    console.print(Panel(f"[bold]Research Query:[/bold] {query}", title="Starting Research"))
    console.print(f"Thread ID: {thread_id}")

    result = run_research(
        query,
        thread_id=thread_id,
        settings=settings,
        auto_approve=auto_approve,
    )

    if result["status"] == "awaiting_approval":
        summary = result.get("state", {})
        critic = summary.get("critic_output", {})
        console.print(Panel(
            f"Verdict: {critic.get('verdict', 'N/A')}\n"
            f"Confidence: {critic.get('overall_confidence', 'N/A')}\n"
            f"Flags: {critic.get('hallucination_flags', [])}",
            title="[yellow]Awaiting Human Approval[/yellow]",
        ))
        console.print(
            f"\nResume with: research-engine resume {thread_id} --decision approve"
        )
        return

    state = result.get("state", {})
    report = state.get("final_report")

    if report:
        console.print(Panel(report.get("executive_summary", ""), title="Executive Summary"))

        table = Table(title="Key Findings")
        table.add_column("#", style="cyan")
        table.add_column("Finding")
        for i, finding in enumerate(report.get("key_findings", []), 1):
            table.add_row(str(i), finding)
        console.print(table)

        if output:
            output.write_text(json.dumps(report, indent=2, default=str))
            console.print(f"\nReport saved to {output}")
    else:
        error = state.get("error", "Unknown error")
        console.print(f"[red]Research failed:[/red] {error}")


@app.command()
def resume(
    thread_id: str = typer.Argument(..., help="Thread ID from paused research"),
    decision: str = typer.Option("approve", "--decision", "-d", help="approve|reject|revise"),
    feedback: str = typer.Option(None, "--feedback", "-f", help="Optional reviewer feedback"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Save report JSON to file"),
):
    """Resume a paused research workflow after human review."""
    result = resume_research(thread_id, decision, feedback)
    state = result.get("state", {})
    report = state.get("final_report")

    if report:
        console.print(Panel(report.get("executive_summary", ""), title="Executive Summary"))
        if output:
            output.write_text(json.dumps(report, indent=2, default=str))
    else:
        console.print(f"Status: {result.get('status')} — {state.get('error', 'No report yet')}")


@app.command()
def index(
    force: bool = typer.Option(False, "--force", help="Force re-index all documents"),
):
    """Index local PDF/Markdown files into ChromaDB."""
    count = index_documents(force_reindex=force)
    console.print(f"Indexed [green]{count}[/green] document chunks")


@app.command()
def evaluate(
    faithfulness: float = typer.Option(0.8, "--faithfulness-threshold"),
    relevance: float = typer.Option(0.8, "--relevance-threshold"),
    no_phoenix: bool = typer.Option(False, "--no-phoenix"),
):
    """Run Ragas evaluation metrics (Faithfulness, Answer Relevance)."""
    console.print("Running Ragas evaluation on golden set...")

    result = run_ragas_evaluation(
        faithfulness_threshold=faithfulness,
        relevance_threshold=relevance,
        enable_phoenix=not no_phoenix,
    )

    console.print(Panel(result.summary(), title="Evaluation Results"))


if __name__ == "__main__":
    app()
