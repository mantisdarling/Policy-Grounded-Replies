"""Offline tests verifying chunking, SHA256 vector caching, and cosine retrieval."""

import pytest
from src.rag.chunker import PolicyChunk, chunk_text, load_policy_chunks
from src.rag.embedder import load_or_build_embedding_index
from src.rag.retriever import PolicyRetriever, cosine_similarity


class StubEmbedder:
    """Deterministic offline embedding stub mapping keywords onto 4D unit basis."""

    def __init__(self, model_name: str = "stub-embed-v1"):
        """Track encode call counts to assert cache hits skip API calls."""
        self.model_name = model_name
        self.document_calls = 0
        self.query_calls = 0

    def _encode_text(self, text: str):
        low = text.lower()
        return (
            1.0 if "refund" in low or "restocking" in low else 0.05,
            1.0 if "shipping" in low or "carrier" in low else 0.05,
            1.0 if "warranty" in low or "pixel" in low else 0.05,
            1.0 if "privacy" in low or "export" in low else 0.05,
        )

    def embed_documents(self, texts):
        """Record document embedding calls and return deterministic vectors."""
        self.document_calls += 1
        return tuple(self._encode_text(t) for t in texts)

    def embed_query(self, query_text: str):
        """Record query embedding calls and return deterministic query vector."""
        self.query_calls += 1
        return self._encode_text(query_text)


def test_chunk_text_section_and_long_window_splitting():
    """Verify chunk_text preserves headings and splits oversized paragraphs with overlap."""
    sample = "[Return Window]\nCustomers have 30 days to return items.\n\n[Fees]\nNo fee for unopened items."
    chunks = chunk_text(sample, source_file="sample.txt", max_words=50, overlap_words=10)
    assert len(chunks) == 2
    assert chunks[0].chunk_id == "sample.txt::chunk_00"
    assert chunks[0].section_heading == "Return Window"
    assert chunks[1].section_heading == "Fees"

    long_body = " ".join(f"word{i}" for i in range(45))
    long_chunks = chunk_text(long_body, source_file="long.txt", max_words=20, overlap_words=5)
    assert len(long_chunks) == 3
    assert all(isinstance(c, PolicyChunk) for c in long_chunks)


def test_load_policy_chunks_from_disk():
    """Verify all five policy files load into focused provenance tagged chunks."""
    chunks = load_policy_chunks()
    assert len(chunks) >= 10
    sources = {chunk.source_file for chunk in chunks}
    assert "refund_policy.txt" in sources
    assert "shipping_policy.txt" in sources
    assert "escalation_policy.txt" in sources
    assert "warranty_and_repairs.txt" in sources
    assert "privacy_and_security.txt" in sources


def test_embedding_cache_reuses_vectors_without_reembedding(tmp_path):
    """Verify second index load hits JSON cache with zero embedding calls."""
    cache_file = tmp_path / "vectors.json"
    chunks = chunk_text(
        "[Refunds]\nRefund window is 30 days.\n\n[Shipping]\nStandard shipping takes 3 days.",
        source_file="test_policy.txt",
    )

    stub_first = StubEmbedder()
    first_index = load_or_build_embedding_index(chunks, cache_path=cache_file, embedder=stub_first)
    assert first_index.stats.cache_hits == 0
    assert first_index.stats.cache_misses == 2
    assert first_index.stats.api_calls == 1
    assert stub_first.document_calls == 1
    assert cache_file.exists()

    stub_second = StubEmbedder()
    second_index = load_or_build_embedding_index(chunks, cache_path=cache_file, embedder=stub_second)
    assert second_index.stats.cache_hits == 2
    assert second_index.stats.cache_misses == 0
    assert second_index.stats.api_calls == 0
    assert stub_second.document_calls == 0

    edited_chunks = chunk_text(
        "[Refunds]\nRefund window is 45 days.\n\n[Shipping]\nStandard shipping takes 3 days.",
        source_file="test_policy.txt",
    )
    stub_third = StubEmbedder()
    third_index = load_or_build_embedding_index(edited_chunks, cache_path=cache_file, embedder=stub_third)
    assert third_index.stats.cache_hits == 1
    assert third_index.stats.cache_misses == 1
    assert stub_third.document_calls == 1


def test_cosine_similarity_and_retriever_ranking(tmp_path):
    """Verify cosine ranking orders relevant chunks first and flags weak matches."""
    assert cosine_similarity((1.0, 0.0), (1.0, 0.0)) == pytest.approx(1.0)
    assert cosine_similarity((1.0, 0.0), (0.0, 1.0)) == pytest.approx(0.0)
    assert cosine_similarity((0.0, 0.0), (1.0, 0.0)) == 0.0

    with pytest.raises(ValueError):
        cosine_similarity((1.0,), (1.0, 2.0))

    chunks = chunk_text(
        "[Refunds]\nRefund and restocking rules.\n\n[Shipping]\nShipping carrier rules.\n\n[Warranty]\nHardware pixel warranty.",
        source_file="rules.txt",
    )
    stub = StubEmbedder()
    corpus = load_or_build_embedding_index(chunks, cache_path=tmp_path / "idx.json", embedder=stub)
    retriever = PolicyRetriever(corpus=corpus, embedder=stub, similarity_threshold=0.75)

    strong = retriever.search("What is the restocking refund policy", top_k=2)
    assert strong.weak_match is False
    assert strong.hits[0].section_heading == "Refunds"
    assert len(strong.hits) == 2

    weak = retriever.search("Do you accept bitcoin payments", top_k=2)
    assert weak.weak_match is True
