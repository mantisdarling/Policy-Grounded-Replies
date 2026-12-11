"""Offline unit tests covering configuration guards, immutability, tickets, and tools."""

from dataclasses import FrozenInstanceError
from types import MappingProxyType
import pytest
from src.config import get_embed_model_name, get_gemini_api_key, get_model_name, get_similarity_threshold
from src.database import CUSTOMERS, ORDERS
from src.rag.chunker import chunk_text
from src.rag.embedder import load_or_build_embedding_index
from src.rag.retriever import PolicyRetriever
from src.tickets import SupportTicket, load_tickets
from src.tools import (
    TOOL_REGISTRY,
    check_refund_eligibility,
    classify_ticket_category,
    escalate_to_human,
    lookup_customer,
    lookup_order_status,
    search_policy_docs,
    set_active_retriever,
)
from tests.test_rag_pipeline import StubEmbedder


def test_config_validation_and_threshold_guards(monkeypatch):
    """Verify credential validation and threshold bounds reject invalid inputs."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="not configured"):
        get_gemini_api_key()

    monkeypatch.setenv("GEMINI_API_KEY", "your_api_key_here")
    with pytest.raises(RuntimeError, match="placeholder"):
        get_gemini_api_key()

    monkeypatch.setenv("GEMINI_API_KEY", "  secret_key_abc  ")
    assert get_gemini_api_key() == "secret_key_abc"

    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_EMBED_MODEL", raising=False)
    assert get_model_name() == "gemini-3.5-flash-lite"
    assert get_embed_model_name() == "gemini-embedding-001"

    monkeypatch.setenv("POLICY_SIMILARITY_THRESHOLD", "1.5")
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        get_similarity_threshold()


def test_database_and_tickets_immutability():
    """Verify CUSTOMERS, ORDERS, and loaded tickets enforce immutability."""
    assert isinstance(CUSTOMERS, MappingProxyType)
    assert isinstance(ORDERS, MappingProxyType)

    with pytest.raises(TypeError):
        CUSTOMERS["fake@example.com"] = None

    with pytest.raises(FrozenInstanceError):
        ORDERS["ORD_7001"].status = "cancelled"

    tickets = load_tickets()
    assert 10 <= len(tickets) <= 15
    assert all(isinstance(t, SupportTicket) for t in tickets)
    with pytest.raises(FrozenInstanceError):
        tickets[0].subject = "edited"


def test_search_policy_docs_tool_strong_and_weak_matches(tmp_path):
    """Verify search_policy_docs returns grounded chunks or weak_match guidance."""
    chunks = chunk_text(
        "[Refunds]\nRefund window is 30 days with 10 percent restocking fee.\n\n"
        "[Shipping]\nCarrier claim requires waiting 7 days.",
        source_file="refund_policy.txt",
    )
    stub = StubEmbedder()
    corpus = load_or_build_embedding_index(chunks, cache_path=tmp_path / "c.json", embedder=stub)
    retriever = PolicyRetriever(corpus=corpus, embedder=stub, similarity_threshold=0.75)

    set_active_retriever(retriever)
    try:
        hit_result = search_policy_docs("restocking fee refund policy", top_k=2)
        assert hit_result["status"] == "success"
        assert hit_result["weak_match"] is False
        assert len(hit_result["chunks"]) == 2
        assert hit_result["chunks"][0]["chunk_id"] == "refund_policy.txt::chunk_00"

        weak_result = search_policy_docs("do you accept bitcoin crypto", top_k=2)
        assert weak_result["status"] == "weak_match"
        assert weak_result["weak_match"] is True
        assert "cannot confirm" in weak_result["guidance"]

        invalid = search_policy_docs("a", top_k=2)
        assert invalid["status"] == "error"
    finally:
        set_active_retriever(None)


def test_domain_tools_and_registry_lock():
    """Verify domain lookup, classification, refund policy, escalation, and registry lock."""
    cust = lookup_customer("  MAYA.KAPOOR@EXAMPLE.COM ")
    assert cust["status"] == "success"
    assert "ORD_7001" in cust["order_ids"]

    bad_email = lookup_customer("user@localhost")
    assert bad_email["status"] == "error"

    order = lookup_order_status("ord_7004")
    assert order["status"] == "success"
    assert order["shipping_status"] == "in_transit"

    cat = classify_ticket_category("Lost overdue package tracking update")
    assert cat["category"] == "shipping"

    eligible = check_refund_eligibility("ORD_7001")
    assert eligible["status"] == "eligible"
    assert eligible["eligible"] is True

    final_sale = check_refund_eligibility("ORD_7005")
    assert final_sale["status"] == "ineligible_standard_refund"
    assert final_sale["is_final_sale"] is True

    esc = escalate_to_human("Customer initiated chargeback dispute")
    assert esc["status"] == "escalated"
    assert esc["assigned_queue"] == "trust_and_safety"

    assert isinstance(TOOL_REGISTRY, MappingProxyType)
    assert set(TOOL_REGISTRY.keys()) == {
        "search_policy_docs",
        "lookup_customer",
        "lookup_order_status",
        "classify_ticket_category",
        "check_refund_eligibility",
        "escalate_to_human",
    }
    with pytest.raises(TypeError):
        TOOL_REGISTRY["injected"] = lambda: None
