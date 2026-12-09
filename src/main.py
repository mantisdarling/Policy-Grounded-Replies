"""Application entrypoint running policy RAG cache checks, ticket triage, and top_k tests."""

import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Dict, Sequence, Tuple
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent import AgentReplyResult, run_policy_agent
from src.config import get_embed_model_name, get_model_name
from src.rag.chunker import load_policy_chunks
from src.rag.embedder import load_or_build_embedding_index
from src.rag.retriever import PolicyRetriever
from src.sensitivity import render_sensitivity_table, run_top_k_sensitivity
from src.tickets import SupportTicket, load_tickets
from src.tools import set_active_retriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logging.getLogger("httpx2").setLevel(logging.WARNING)
logging.getLogger("google_genai").setLevel(logging.WARNING)

console = Console()


@dataclass(frozen=True)
class PolicyBatchSummary:
    """Immutable metrics summary across a completed policy grounded ticket batch."""

    total_tickets: int
    category_counts: MappingProxyType
    retrieval_used_count: int
    cited_tickets_count: int
    unverified_citation_count: int
    escalation_count: int
    safety_cap_hits: int


def compute_policy_batch_summary(results: Sequence[AgentReplyResult]):
    """Aggregate category distribution, retrieval usage, citations, and escalations."""
    counts: Dict[str, int] = {
        "billing": 0,
        "shipping": 0,
        "bug": 0,
        "other": 0,
    }
    retrieval_used_count = 0
    cited_tickets_count = 0
    unverified_citation_count = 0
    escalation_count = 0
    safety_cap_hits = 0

    for item in results:
        category_key = item.suggested_category if item.suggested_category in counts else "other"
        counts[category_key] += 1
        if item.retrieval_called:
            retrieval_used_count += 1
        if item.policy_citations:
            cited_tickets_count += 1
        unverified_citation_count += len(item.unverified_citations)
        if item.escalated:
            escalation_count += 1
        if item.hit_safety_cap:
            safety_cap_hits += 1

    return PolicyBatchSummary(
        total_tickets=len(results),
        category_counts=MappingProxyType(counts),
        retrieval_used_count=retrieval_used_count,
        cited_tickets_count=cited_tickets_count,
        unverified_citation_count=unverified_citation_count,
        escalation_count=escalation_count,
        safety_cap_hits=safety_cap_hits,
    )


def render_policy_summary_table(
    summary: PolicyBatchSummary,
    results: Sequence[AgentReplyResult],
):
    """Render per ticket citations, retrieval calls, and batch telemetry."""
    table = Table(title="Policy Grounded Triage Results", show_lines=True)
    table.add_column("Ticket", style="cyan", no_wrap=True)
    table.add_column("Category", style="green", no_wrap=True)
    table.add_column("Retrieval", style="blue", no_wrap=True)
    table.add_column("Cited Chunks", style="yellow")
    table.add_column("Escalated", style="magenta", no_wrap=True)
    table.add_column("Rounds", justify="right", no_wrap=True)

    for item in results:
        cited_label = ", ".join(item.policy_citations) if item.policy_citations else "none"
        table.add_row(
            item.ticket_id,
            item.suggested_category,
            "yes" if item.retrieval_called else "no",
            cited_label,
            "yes" if item.escalated else "no",
            str(item.rounds_used),
        )

    console.print(table)

    metrics_body = (
        f"Total Tickets Processed: {summary.total_tickets}\n"
        f"Categories: billing={summary.category_counts['billing']}, "
        f"shipping={summary.category_counts['shipping']}, "
        f"bug={summary.category_counts['bug']}, "
        f"other={summary.category_counts['other']}\n"
        f"Tickets Using Policy Retrieval: {summary.retrieval_used_count}/{summary.total_tickets}\n"
        f"Tickets With Verified Citations: {summary.cited_tickets_count}/{summary.total_tickets}\n"
        f"Unverified Citations Flagged: {summary.unverified_citation_count}\n"
        f"Human Escalations: {summary.escalation_count}\n"
        f"Safety Cap Hits: {summary.safety_cap_hits}"
    )
    console.print(
        Panel(
            metrics_body,
            title="Batch RAG Telemetry Summary",
            border_style="bold green",
        )
    )


def initialize_policy_retriever():
    """Load policy chunks, initialize hash cache, and verify zero re-embedding on reload."""
    chunks = load_policy_chunks()
    first_index = load_or_build_embedding_index(chunks)
    warm_index = load_or_build_embedding_index(chunks)

    cache_panel = (
        f"Policy Chunks Indexed: {first_index.stats.total_chunks}\n"
        f"Embedding Model: {get_embed_model_name()} ({first_index.stats.dimensions} dims)\n"
        f"Startup Load: hits={first_index.stats.cache_hits}, "
        f"misses={first_index.stats.cache_misses}, api_calls={first_index.stats.api_calls}\n"
        f"Warm Cache Reload: hits={warm_index.stats.cache_hits}, "
        f"misses={warm_index.stats.cache_misses}, api_calls={warm_index.stats.api_calls}"
    )
    console.print(
        Panel(
            cache_panel,
            title="Policy Embedding Cache Verification",
            border_style="bold cyan",
        )
    )
    retriever = PolicyRetriever(corpus=warm_index)
    set_active_retriever(retriever)
    return retriever


def run_policy_rag_suite(delay_seconds: float = 0.5, include_sensitivity: bool = True):
    """Run full policy grounded ticket suite and optional top_k sensitivity comparison."""
    tickets: Tuple[SupportTicket, ...] = load_tickets()
    model_name = get_model_name()

    console.print(
        Panel(
            f"Starting Policy Grounded Support Agent Suite ({len(tickets)} tickets)\n"
            f"Chat Model: {model_name} | Embedding Model: {get_embed_model_name()}",
            title="Policy Grounded Support Suite",
            border_style="bold blue",
        )
    )

    initialize_policy_retriever()

    results = []
    for index, ticket in enumerate(tickets, start=1):
        console.print(
            Panel(
                f"Ticket {index} of {len(tickets)}: {ticket.ticket_id}\n"
                f"Subject: {ticket.subject}",
                title=f"Processing {ticket.ticket_id}",
                border_style="cyan",
            )
        )
        result = run_policy_agent(ticket)
        results.append(result)
        if index < len(tickets) and delay_seconds > 0:
            time.sleep(delay_seconds)

    summary = compute_policy_batch_summary(results)
    render_policy_summary_table(summary, results)

    sensitivity_rows = ()
    if include_sensitivity:
        console.print(
            Panel(
                "Running top_k=1 vs top_k=3 Sensitivity Comparison on Tricky Multi Clause Tickets",
                title="Top K Sensitivity Evaluation",
                border_style="bold yellow",
            )
        )
        sensitivity_rows = run_top_k_sensitivity(
            tickets,
            delay_seconds=delay_seconds,
        )
        render_sensitivity_table(sensitivity_rows)

    return results, summary, sensitivity_rows


if __name__ == "__main__":
    run_policy_rag_suite()
