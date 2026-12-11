"""Offline tests for RAG policy agent loop, citation verification, and top_k sensitivity."""

import logging
from types import SimpleNamespace
import pytest
from google.genai import errors as genai_errors
from google.genai import types
from src.agent import AgentReplyResult, parse_policy_response, run_policy_agent
from src.main import compute_policy_batch_summary
from src.rag.chunker import chunk_text
from src.rag.embedder import load_or_build_embedding_index
from src.rag.retriever import PolicyRetriever
from src.sensitivity import run_top_k_sensitivity
from src.tickets import SupportTicket
from src.tools import set_active_retriever
from tests.test_rag_pipeline import StubEmbedder


class FakeModelsEndpoint:
    """Deterministic stub mimicking client.models.generate_content."""

    def __init__(self, scripted_responses):
        """Store ordered response sequence for multi round calls."""
        self._responses = list(scripted_responses)
        self.calls = 0

    def generate_content(self, model, contents, config):
        """Return next scripted response."""
        if self.calls >= len(self._responses):
            return self._responses[-1]
        response = self._responses[self.calls]
        self.calls += 1
        return response


class FakeGenaiClient:
    """Offline substitute for google.genai.Client."""

    def __init__(self, scripted_responses):
        """Expose fake models attribute."""
        self.models = FakeModelsEndpoint(scripted_responses)


def _tool_response(calls):
    """Build mock model response requesting tool invocations."""
    function_calls = [SimpleNamespace(name=name, args=args) for name, args in calls]
    parts = [types.Part.from_function_call(name=name, args=args) for name, args in calls]
    candidate = SimpleNamespace(content=types.Content(role="model", parts=parts))
    return SimpleNamespace(candidates=[candidate], function_calls=function_calls, text=None)


def _text_response(text):
    """Build terminal mock model response."""
    candidate = SimpleNamespace(
        content=types.Content(role="model", parts=[types.Part.from_text(text=text)])
    )
    return SimpleNamespace(candidates=[candidate], function_calls=None, text=text)


def _install_stub_retriever(tmp_path):
    """Configure deterministic in memory stub retriever for offline agent tests."""
    chunks = chunk_text(
        "[Refund Window]\nRefund window is 30 days from delivery.\n\n"
        "[Restocking Fee]\nOpened hardware over 250 USD incurs 10 percent restocking fee.\n\n"
        "[Shipping Cutoff]\nStandard shipping takes 3 to 5 business days.",
        source_file="refund_policy.txt",
    )
    stub = StubEmbedder()
    corpus = load_or_build_embedding_index(chunks, cache_path=tmp_path / "vec.json", embedder=stub)
    retriever = PolicyRetriever(corpus=corpus, embedder=stub, similarity_threshold=0.75)
    set_active_retriever(retriever)


def test_agent_policy_retrieval_and_verified_citations(tmp_path):
    """Verify agent retrieves chunks, verifies citations, and grounds reply."""
    _install_stub_retriever(tmp_path)
    try:
        ticket = SupportTicket(
            ticket_id="TKT_201",
            subject="Opened monitor return",
            body="Can I return my opened 4K monitor without its box?",
            customer_email="maya.kapoor@example.com",
            order_id="ORD_7001",
        )
        fake_client = FakeGenaiClient(
            [
                _tool_response(
                    [
                        ("lookup_order_status", {"order_id": "ORD_7001"}),
                        ("check_refund_eligibility", {"order_id": "ORD_7001"}),
                        ("search_policy_docs", {"query": "opened monitor restocking fee refund", "top_k": 3}),
                    ]
                ),
                _text_response(
                    "Category: billing\n"
                    "Policy Citations: refund_policy.txt::chunk_00, refund_policy.txt::chunk_01\n"
                    "Draft Reply: Order ORD_7001 is within the 30 day window, with a 10 percent restocking fee."
                ),
            ]
        )

        result = run_policy_agent(ticket, client=fake_client, show_panels=False)
        assert isinstance(result, AgentReplyResult)
        assert result.retrieval_called is True
        assert result.suggested_category == "billing"
        assert "refund_policy.txt::chunk_00" in result.policy_citations
        assert "refund_policy.txt::chunk_01" in result.policy_citations
        assert result.unverified_citations == ()
        assert len(result.retrieved_chunks) == 3
    finally:
        set_active_retriever(None)


def test_agent_flags_unverified_citations_and_handles_missing_policy(tmp_path, caplog):
    """Verify unretrieved citations trigger warnings and uncovered topics abstain."""
    _install_stub_retriever(tmp_path)
    try:
        ticket = SupportTicket(
            ticket_id="TKT_213",
            subject="Bitcoin checkout policy",
            body="Do you accept Bitcoin payments?",
            customer_email="liam.chen@example.com",
            order_id=None,
        )
        fake_client = FakeGenaiClient(
            [
                _tool_response([("search_policy_docs", {"query": "bitcoin crypto payment", "top_k": 3})]),
                _text_response(
                    "Category: billing\n"
                    "Policy Citations: invented_policy.txt::chunk_99\n"
                    "Draft Reply: I cannot confirm cryptocurrency support because it is not covered in policy docs."
                ),
            ]
        )

        with caplog.at_level(logging.WARNING):
            result = run_policy_agent(ticket, client=fake_client, show_panels=False)

        assert result.policy_citations == ()
        assert result.unverified_citations == ("invented_policy.txt::chunk_99",)
        assert "cannot confirm" in result.draft_reply.lower()
        assert any("unretrieved chunk IDs" in record.message for record in caplog.records)
    finally:
        set_active_retriever(None)


def test_agent_safety_cap_empty_candidate_and_429_retry(monkeypatch, caplog):
    """Verify safety cap, empty candidate escalation, and 429 retry backoff."""
    ticket = SupportTicket(
        ticket_id="TKT_CAP",
        subject="Loop check",
        body="Check order status forever.",
        customer_email="maya.kapoor@example.com",
        order_id="ORD_7001",
    )
    loop_resp = _tool_response([("lookup_order_status", {"order_id": "ORD_7001"})])
    with caplog.at_level(logging.WARNING):
        cap_res = run_policy_agent(
            ticket,
            client=FakeGenaiClient([loop_resp]),
            max_iterations=5,
            show_panels=False,
        )
    assert cap_res.hit_safety_cap is True
    assert cap_res.rounds_used == 5
    assert cap_res.escalated is True
    assert any("Safety cap reached" in r.message for r in caplog.records)

    empty_resp = SimpleNamespace(candidates=[], function_calls=None, text=None)
    empty_res = run_policy_agent(
        ticket,
        client=FakeGenaiClient([empty_resp]),
        show_panels=False,
    )
    assert empty_res.escalated is True

    sleep_calls = []
    monkeypatch.setattr("src.agent.time.sleep", lambda s: sleep_calls.append(s))

    class FlakyEndpoint:
        def __init__(self):
            self.attempts = 0

        def generate_content(self, model, contents, config):
            self.attempts += 1
            if self.attempts == 1:
                raise genai_errors.APIError(
                    429,
                    {"error": {"code": 429, "message": "Rate limit hit. Please retry in 8s."}},
                )
            return _text_response("Category: shipping\nPolicy Citations: none\nDraft Reply: On time.")

    retry_res = run_policy_agent(
        ticket,
        client=SimpleNamespace(models=FlakyEndpoint()),
        show_panels=False,
    )
    assert retry_res.suggested_category == "shipping"
    assert sleep_calls == [10.0]


def test_top_k_sensitivity_and_batch_summary(tmp_path):
    """Verify top_k=1 vs top_k=3 comparison forces top_k and captures coverage delta."""
    _install_stub_retriever(tmp_path)
    try:
        tickets = (
            SupportTicket(
                ticket_id="TKT_201",
                subject="Opened monitor",
                body="Restocking fee and 30 day return window?",
                customer_email="maya.kapoor@example.com",
                order_id="ORD_7001",
            ),
        )
        fake_client = FakeGenaiClient(
            [
                _tool_response([("search_policy_docs", {"query": "refund restocking fee", "top_k": 3})]),
                _text_response(
                    "Category: billing\n"
                    "Policy Citations: refund_policy.txt::chunk_00\n"
                    "Draft Reply: Covered by 30 day window."
                ),
                _tool_response([("search_policy_docs", {"query": "refund restocking fee", "top_k": 1})]),
                _text_response(
                    "Category: billing\n"
                    "Policy Citations: refund_policy.txt::chunk_00, refund_policy.txt::chunk_01\n"
                    "Draft Reply: Covered by 30 day window and 10 percent restocking fee."
                ),
            ]
        )

        rows = run_top_k_sensitivity(
            tickets,
            ticket_ids=("TKT_201",),
            client=fake_client,
            show_panels=False,
        )
        assert len(rows) == 1
        assert len(rows[0].k1_chunks) == 1
        assert len(rows[0].k3_chunks) == 3

        cat, cited, unverified, reply = parse_policy_response(
            "Draft Reply: Grounded.\nCategory: other\nPolicy Citations: none",
            (),
            (),
        )
        assert cat == "other"
        assert cited == ()
        assert unverified == ()
        assert reply == "Grounded."

        summary = compute_policy_batch_summary(
            (
                AgentReplyResult(
                    "T1",
                    "billing",
                    ("refund_policy.txt::chunk_00",),
                    (),
                    (),
                    True,
                    ("search_policy_docs",),
                    (),
                    "ok",
                    False,
                    None,
                    2,
                    False,
                    "m",
                ),
            )
        )
        assert summary.retrieval_used_count == 1
        assert summary.cited_tickets_count == 1
    finally:
        set_active_retriever(None)
