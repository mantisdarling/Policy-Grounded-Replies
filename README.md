# Policy Grounded Support Replies (RAG Agent)

A retrieval augmented support agent that grounds customer replies in internal company policy documents using `gemini-embedding-001`, a SHA256 content addressed vector cache, cosine similarity retrieval exposed as a tool, and citation verification on `gemini-3.5-flash-lite`.

Repository: https://github.com/mantisdarling/Policy-Grounded-Replies

## System Architecture

Policy claims are backed by retrieved document chunks rather than model memory. Retrieval runs as a callable tool (`search_policy_docs`) inside the bounded agent loop alongside order, customer, classification, refund, and escalation tools:

```
[ Support Ticket (tickets.json) ]
        │
        ▼
[ Gemini 3.5 Flash Lite ] (temperature: 0.0, max 5 rounds)
        │
        ├──▶ [ Domain Tools ] (lookup_customer, lookup_order_status, check_refund_eligibility, escalate_to_human)
        │
        └──▶ [ search_policy_docs(query, top_k=3) ]
                     │
                     ▼
             [ PolicyRetriever ] (Cosine similarity, threshold: 0.72)
                     │
                     ▼
             [ EmbeddingCacheIndex ] (gemini-embedding-001, 3072 dims, JSON SHA256 cache)
                     │
                     ▼
             [ policies/*.txt ] (12 section chunks across 5 documents)
        │
        ▼
[ Citation Integrity Check ] (Verifies Policy Citations match retrieved chunk IDs)
        │
        ▼
[ Category + Policy Citations + Grounded Draft Reply ]
```

## Policy Knowledge Base

Five `.txt` policy files under `policies/` define concrete, citable company rules:

* `policies/refund_policy.txt`: 30 day return window from delivery, 5 to 7 business day settlement, 10 percent restocking fee on opened hardware over 250 USD missing original packaging, final sale rules, and 14 day damaged on arrival replacement exceptions.
* `policies/shipping_policy.txt`: 1 to 2 business day warehouse processing, Standard vs Express transit times, 75 USD free shipping threshold, pre handoff address change cutoff, and 7 day waiting rule for lost package carrier claims.
* `policies/escalation_policy.txt`: Mandatory escalation triggers (chargebacks, legal threats, duplicate charges, missing orders, 5xx failures) and SLA targets across specialist queues.
* `policies/warranty_and_repairs.txt`: 1 year hardware warranty coverage, dead pixel rules, accidental damage exclusions, and prepaid RMA workflow.
* `policies/privacy_and_security.txt`: 30 day verified data export and deletion handling and strict confidentiality rules.

Topics intentionally omitted from all documents (such as post purchase price matching, cryptocurrency checkout, and customs duty reimbursement) test honest abstention.

## Chunking, Embedding Cache, and Retrieval

* **Section Aware Chunking (`src/rag/chunker.py`):** `chunk_text()` preserves paragraph and section boundaries (`chunk_id` format `refund_policy.txt::chunk_00`), splits oversized blocks with configurable word overlap, and computes a deterministic SHA256 `content_hash` over `source_file::text`.
* **Persistent JSON Vector Cache (`src/rag/embedder.py`):** `load_or_build_embedding_index()` writes `cache/policy_embeddings.json` keyed by `content_hash`. Unchanged chunks hit the cache with `0` API calls on subsequent runs; modifying a single paragraph re embeds only that chunk.
* **Cosine Similarity Search (`src/rag/retriever.py`):** `PolicyRetriever.search()` embeds queries with `RETRIEVAL_QUERY` framing, ranks all chunks by cosine similarity, and flags `weak_match=True` whenever the top score falls below `0.72`.
* **Traceable Output (`src/agent.py`):** Every final answer outputs `Category:`, `Policy Citations:`, and `Draft Reply:`. `parse_policy_response()` verifies every cited `chunk_id` against chunks actually returned by `search_policy_docs` during that ticket run.

## Live Evaluation and Stretch Goal Findings

Running `python src/main.py` end to end verified every acceptance target:

* **Cache Reuse:** Cold index build embedded `12` chunks (`3072` dimensions, `hits=0, misses=12, api_calls=1`); immediate reload reused all `12` vectors from disk (`hits=12, misses=0, api_calls=0`).
* **On Demand Policy Grounding:** Across `13` sample tickets, `11/13` invoked `search_policy_docs` before replying (`7/13` cited verified chunks such as `refund_policy.txt::chunk_00` and `refund_policy.txt::chunk_01` for `TKT_201`), while `2/13` (`TKT_210` duplicate charge dispute and `TKT_211` iOS login crash) skipped unnecessary policy lookups and escalated directly.
* **Citation Integrity:** `0` unverified citations were flagged across the entire batch.
* **Missing Policy Abstention:** On `TKT_212` (price match guarantee, top score `0.69`) and `TKT_213` (cryptocurrency and customs duty reimbursement, top score `0.66`), retrieval flagged `weak_match=True`, `Policy Citations` recorded `none`, and the agent responded that it cannot confirm those rules from company documentation.
* **`top_k=1` vs `top_k=3` Sensitivity Comparison:** Evaluating `TKT_201`, `TKT_204`, and `TKT_205` at both settings showed `top_k=1` retrieved only a single chunk (`refund_policy.txt::chunk_01` on `TKT_201`), whereas `top_k=3` surfaced both the 30 day window (`chunk_00`) and 10 percent restocking fee (`chunk_01`) for complete citation coverage.

## Repository Structure

```
policyRagAgent/
  .env.example
  .gitignore
  requirements.txt
  README.md
  tickets.json
  policies/
    escalation_policy.txt
    privacy_and_security.txt
    refund_policy.txt
    shipping_policy.txt
    warranty_and_repairs.txt
  src/
    __init__.py
    config.py
    database.py
    tickets.py
    tools.py
    instructions.py
    agent.py
    sensitivity.py
    main.py
    rag/
      __init__.py
      chunker.py
      embedder.py
      retriever.py
  tests/
    __init__.py
    test_rag_pipeline.py
    test_tools_and_data.py
    test_agent_and_sensitivity.py
```

## Setup and Usage

Clone the repository and install dependencies:

```powershell
git clone https://github.com/mantisdarling/Policy-Grounded-Replies.git
cd Policy-Grounded-Replies
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `.env` from `.env.example` and add your Gemini API key:

```powershell
cp .env.example .env
```

```
GEMINI_API_KEY=your_actual_api_key_here
```

Run the live cache check, 13 ticket evaluation, and `top_k` sensitivity comparison:

```powershell
python src/main.py
```

## Offline Unit Tests

Run all offline `pytest` checks without an API key or network connectivity:

```powershell
pytest -v
```

All `12` unit tests verify section chunking, SHA256 cache hits and partial invalidation (`0` API calls on cache hit), cosine ranking, credential guards, immutable stores, `search_policy_docs` weak match guidance, citation verification, missing policy abstention, safety cap warnings, `429` retry recovery, and `top_k` sensitivity.
