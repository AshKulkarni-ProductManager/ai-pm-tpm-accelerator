import math
from collections import Counter

# 1. Sample internal corpus mixing general policies & restricted Director+ comp docs
DOCS = [
    {"id": "doc_1", "role": "employee", "text": "Standard parental leave is 16 weeks paid for all full-time staff."},
    {"id": "doc_2", "role": "employee", "text": "Expense policy POL-409B: meals above $75 require itemized receipts."},
    {"id": "doc_3", "role": "director", "text": "Executive bonus pool FY26 target is 35% of base salary under POL-409X."},
    {"id": "doc_4", "role": "employee", "text": "Travel meals are reimbursed within 14 days of trip completion."},
]

def tokenize(text: str) -> list[str]:
    # Split text on whitespace, strip punctuation from edges, and lowercase every token
    return [w.strip(".,:;!?()").lower() for w in text.split()]

def naive_cosine_score(query: str, doc_text: str) -> float:
    # Convert both the user query and document text into word-frequency dictionaries (term vectors)
    q_vec, d_vec = Counter(tokenize(query)), Counter(tokenize(doc_text))
    # Find the set of shared words that appear in both the query and the document
    overlap = set(q_vec.keys()) & set(d_vec.keys())
    # Compute the dot product (numerator) by multiplying matching term frequencies
    numerator = sum(q_vec[w] * d_vec[w] for w in overlap)
    # Compute the Euclidean vector magnitudes (L2 norms) for query and document to normalize length
    denom = math.sqrt(sum(v**2 for v in q_vec.values())) * math.sqrt(sum(v**2 for v in d_vec.values()))
    # Return cosine similarity between 0.0 and 1.0 (guarding against division by zero on empty strings)
    return numerator / denom if denom else 0.0

def search_v1(query: str, top_k: int = 2):
    # Score EVERY document in DOCS globally without checking the user's role or permissions
    scored = [(naive_cosine_score(query, d["text"]), d) for d in DOCS]
    # Sort all candidate documents from highest similarity score to lowest
    scored.sort(key=lambda x: x[0], reverse=True)
    # Return only the top_k results (which may include restricted Director+ documents!)
    return scored[:top_k]

if __name__ == "__main__":
    # Bug 1: An unauthenticated employee query leaks Director-only compensation data (doc_3)
    print("Query 1 (Security Leak):", search_v1("bonus pool POL-409X"))
    # Bug 2: Broad phrasing treats common words equally and buries exact policy rules
    print("Query 2 (Ranking Drift):", search_v1("receipt rules for meals"))