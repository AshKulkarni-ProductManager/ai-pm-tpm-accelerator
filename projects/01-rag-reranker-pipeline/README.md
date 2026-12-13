# Project 01: Hybrid RAG & Cross-Encoder Reranking Engine

## 1. Why I Built This Tool
In enterprise Q&A systems, naive vector search (`v1_naive_rag.py`) fails in two critical ways: it leaks restricted documents across permission boundaries when filtering happens post-retrieval, and it misses exact policy IDs or SKUs (such as `POL-409B` vs. `POL-409X`) because dense embeddings blur rare alphanumeric tokens. I built this two-stage retrieval engine (`v2_hybrid_reranked.py`) to demonstrate how combining pre-retrieval ACL isolation, BM25 lexical scoring, and pairwise cross-encoder reranking eliminates permission leaks and sharply improves Top-K recall.

## 2. Who It Is For
- **Internal Enterprise Employees & HR/Legal Ops:** Employees querying thousands of internal HR, travel, and compliance documents who need fast, citation-backed answers without seeing restricted executive compensation policies.
- **AI Platform & Security Engineers:** Teams designing multi-tenant retrieval pipelines that require deterministic role-based access control (RBAC/ACL) guarantees before context assembly.

## 3. Architectural & Product Trade-Offs Made
- **Pre-Retrieval ACL Filtering vs. Global Vector Index:** Filtering documents by user role *before* scoring adds slight query-routing logic, but guarantees 0% cross-role leakage into the LLM context window (eliminating prompt-injection exfiltration risk).
- **Two-Stage Reranking vs. Single-Stage Retrieval:** Running a cross-encoder reranker over top candidate chunks adds ~40–90ms of pipeline latency and extra compute cost, but promotes exact policy matches into Top-2 context—preventing downstream hallucinations and reducing wasted LLM input tokens.
- **BM25 + Semantic Fusion vs. Pure Long-Context Stuffing:** Instead of stuffing 40,000+ documents into a massive prompt every turn (high token COGS and "lost-in-the-middle" degradation), hybrid retrieval keeps prompt size compact and predictable.

## 4. How to Run It Locally (VS Code)
### Prerequisites
- Python 3.10+ (uses standard library `math` and `collections`—zero external dependencies required for the core benchmark)

### Step-by-Step Execution
```bash
# 1. Run the bare-bones v1 baseline to observe ACL leakage & ranking drift
python projects/01-rag-reranker-pipeline/v1_naive_rag.py

# 2. Run the optimized v2 pipeline with pre-retrieval ACLs, BM25 & cross-encoder reranking
python projects/01-rag-reranker-pipeline/v2_hybrid_reranked.py
```

### Expected Output
- `v1_naive_rag.py` returns `doc_3` (restricted Director bonus pool) to an unauthenticated query.
- `v2_hybrid_reranked.py` blocks `doc_3` at the ACL layer for `user_role="employee"` and ranks `POL-409B` #1 for receipt policy queries.