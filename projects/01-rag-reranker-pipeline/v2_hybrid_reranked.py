import math
from collections import Counter

# 1. Sample internal corpus mixing general policies & restricted Director+ comp docs
DOCS = [
    {"id": "doc_1", "role": "employee", "text": "Standard parental leave is 16 weeks paid for all full-time staff."},
    {"id": "doc_2", "role": "employee", "text": "Expense policy POL-409B: meals above $75 require itemized receipts."},
    {"id": "doc_3", "role": "director", "text": "Executive bonus pool FY26 target is 35% of base salary under POL-409X."},
    {"id": "doc_4", "role": "employee", "text": "Travel meals are reimbursed within 14 days of trip completion."},
]

# Define which document permission tiers each user role is authorized to access
ROLE_HIERARCHY = {"employee": ["employee"], "director": ["employee", "director"]}

def tokenize(text: str) -> list[str]:
    # Normalize text into clean lowercase tokens for lexical and reranking comparisons
    return [w.strip(".,:;!?()").lower() for w in text.split()]

# Optimization 1: Pre-Retrieval ACL Filter (Zero permission leakage)
def filter_by_acl(docs: list[dict], user_role: str) -> list[dict]:
    # Look up allowed document roles for this user (defaulting safely to least-privilege "employee")
    allowed = set(ROLE_HIERARCHY.get(user_role, ["employee"]))
    # Discard unauthorized documents BEFORE any retrieval or LLM context assembly occurs
    return [d for d in docs if d["role"] in allowed]

# Optimization 2: BM25 Lexical Scoring (Boosts rare exact codes like POL-409B)
def bm25_score(query_tokens: list[str], doc_tokens: list[str], corpus: list[list[str]], k1=1.5, b=0.75) -> float:
    # Calculate average document length across the authorized corpus to normalize long vs. short docs
    avg_len = sum(len(d) for d in corpus) / max(1, len(corpus))
    # Count in how many documents each unique term appears (document frequency)
    doc_freq = Counter(t for d in corpus for t in set(d))
    # Count how many times each term appears inside this specific candidate document (term frequency)
    tf = Counter(doc_tokens)
    # Initialize cumulative BM25 relevance score
    score = 0.0
    for term in query_tokens:
        # Skip query words that do not appear in this document at all
        if term not in tf:
            continue
        # Compute Inverse Document Frequency (IDF): rare codes like "pol-409b" get much higher weight than "the"
        idf = math.log((len(corpus) - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5) + 1)
        # Apply BM25 term-frequency saturation and document-length normalization (controlled by k1 and b)
        denom = tf[term] + k1 * (1 - b + b * (len(doc_tokens) / avg_len))
        # Accumulate weighted term score into total document BM25 score
        score += idf * ((tf[term] * (k1 + 1)) / denom)
    return score

# Optimization 3: Cross-Encoder Reranker (Jointly scores query + candidate passage)
def cross_encoder_rerank(query: str, candidates: list[dict], top_k: int = 2) -> list[tuple[float, dict]]:
    # Convert query into a set of unique lowercase tokens for fast exact-match inspection
    q_terms = set(tokenize(query))
    # Store tuples of (joint_rerank_score, document_dict)
    reranked = []
    for doc in candidates:
        # Tokenize candidate passage to evaluate fine-grained query-passage alignment
        d_terms = tokenize(doc["text"])
        # Count how many tokens in the passage directly match terms in the user's query
        exact_hits = sum(1 for t in d_terms if t in q_terms)
        # Award a strong interaction bonus when exact policy codes (e.g., pol-409b) match in both query & doc
        bigram_bonus = 1.5 if any(t.startswith("pol-") and t in q_terms for t in d_terms) else 0.0
        # Combine normalized term overlap with the exact-code interaction bonus
        joint_score = (exact_hits / max(1, len(q_terms))) + bigram_bonus
        # Save rounded score alongside the candidate document
        reranked.append((round(joint_score, 3), doc))
    # Re-sort the small candidate pool by the higher-precision cross-encoder score
    reranked.sort(key=lambda x: x[0], reverse=True)
    # Return only the sharpest top_k passages for the LLM prompt
    return reranked[:top_k]

def search_v2(query: str, user_role: str = "employee", top_k: int = 2):
    # Stage A: Enforce row-level ACLs BEFORE retrieval so restricted docs never enter the candidate pool
    authorized_docs = filter_by_acl(DOCS, user_role)
    # Pre-tokenize the authorized corpus once so BM25 can compute corpus-wide IDF statistics
    tokenized_corpus = [tokenize(d["text"]) for d in authorized_docs]
    # Tokenize the incoming user query
    q_tokens = tokenize(query)

    # Stage B: Pull top-3 candidate chunks quickly using BM25 lexical scoring
    candidates = sorted(
        authorized_docs,
        key=lambda d: bm25_score(q_tokens, tokenize(d["text"]), tokenized_corpus),
        reverse=True,
    )[:3]

    # Stage C: Rerank the top candidates jointly with a cross-encoder for final top-K precision
    return cross_encoder_rerank(query, candidates, top_k=top_k)

if __name__ == "__main__":
    # Verify that Director+ compensation doc_3 is completely invisible to an employee
    print("Employee Query (ACL Protected):", search_v2("bonus pool POL-409X", user_role="employee"))
    # Verify that exact policy code POL-409B is promoted to #1 by BM25 + cross-encoder reranking
    print("Employee Query (Reranked Precision):", search_v2("receipt rules POL-409B meals", user_role="employee"))