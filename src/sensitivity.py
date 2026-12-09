"""Sensitivity benchmark comparing top_k=1 and top_k=3 policy retrieval."""

import time
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple
from google import genai
from rich.console import Console
from rich.table import Table
from src.agent import run_policy_agent
from src.tickets import SupportTicket

DEFAULT_TRICKY_TICKET_IDS: Tuple[str, ...] = ("TKT_201", "TKT_204", "TKT_205")
console = Console()


@dataclass(frozen=True)
class TopKComparisonRow:
    """Immutable comparison row capturing top_k=1 vs top_k=3 retrieval and replies."""

    ticket_id: str
    k1_chunks: Tuple[str, ...]
    k1_citations: Tuple[str, ...]
    k1_reply: str
    k3_chunks: Tuple[str, ...]
    k3_citations: Tuple[str, ...]
    k3_reply: str


def run_top_k_sensitivity(
    tickets: Sequence[SupportTicket],
    ticket_ids: Sequence[str] = DEFAULT_TRICKY_TICKET_IDS,
    client: Optional[genai.Client] = None,
    show_panels: bool = False,
    delay_seconds: float = 0.0,
):
    """Execute tricky multi clause tickets at top_k=1 and top_k=3 for comparison."""
    target_set = set(ticket_ids)
    selected = [ticket for ticket in tickets if ticket.ticket_id in target_set]
    rows = []

    for index, ticket in enumerate(selected, start=1):
        res_k1 = run_policy_agent(
            ticket,
            client=client,
            default_top_k=1,
            show_panels=show_panels,
        )
        if delay_seconds > 0:
            time.sleep(delay_seconds)

        res_k3 = run_policy_agent(
            ticket,
            client=client,
            default_top_k=3,
            show_panels=show_panels,
        )
        if index < len(selected) and delay_seconds > 0:
            time.sleep(delay_seconds)

        rows.append(
            TopKComparisonRow(
                ticket_id=ticket.ticket_id,
                k1_chunks=tuple(chunk.chunk_id for chunk in res_k1.retrieved_chunks),
                k1_citations=res_k1.policy_citations,
                k1_reply=res_k1.draft_reply,
                k3_chunks=tuple(chunk.chunk_id for chunk in res_k3.retrieved_chunks),
                k3_citations=res_k3.policy_citations,
                k3_reply=res_k3.draft_reply,
            )
        )

    return tuple(rows)


def render_sensitivity_table(rows: Sequence[TopKComparisonRow]):
    """Render a side by side rich table comparing top_k=1 and top_k=3 outputs."""
    table = Table(title="Top K Sensitivity Comparison (top_k=1 vs top_k=3)", show_lines=True)
    table.add_column("Ticket", style="cyan", no_wrap=True)
    table.add_column("top_k=1 Chunks & Citations", style="yellow")
    table.add_column("top_k=3 Chunks & Citations", style="green")
    table.add_column("Reply Coverage Delta", style="magenta")

    for row in rows:
        k1_text = (
            f"Retrieved: {', '.join(row.k1_chunks) or 'none'}\n"
            f"Cited: {', '.join(row.k1_citations) or 'none'}"
        )
        k3_text = (
            f"Retrieved: {', '.join(row.k3_chunks) or 'none'}\n"
            f"Cited: {', '.join(row.k3_citations) or 'none'}"
        )
        delta_text = (
            f"k1 ({len(row.k1_chunks)} chunks): {row.k1_reply[:110]}...\n\n"
            f"k3 ({len(row.k3_chunks)} chunks): {row.k3_reply[:110]}..."
        )
        table.add_row(row.ticket_id, k1_text, k3_text, delta_text)

    console.print(table)
