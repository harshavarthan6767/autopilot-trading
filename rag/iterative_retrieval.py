"""
Iterative retrieval — multi-hop RAG for deeper reasoning on complex queries.
"""

from rag.retriever import retrieve_trade_history


def iterative_retrieve(ticker: str, query: str, depth: int = 2) -> list[str]:
    """
    Multi-hop retrieval: retrieve, refine query, retrieve again.
    Useful for the Risk Officer to surface nuanced historical patterns.
    """
    all_results = []

    # Hop 1: broad retrieval
    hop1 = retrieve_trade_history(ticker, n_results=5)
    all_results.extend(hop1)

    if depth >= 2 and len(hop1) > 0:
        # Hop 2: refine based on hop 1 context
        # Look for specific patterns
        refined_terms = []
        for doc in hop1:
            if "profitable" in doc.lower() or "gain" in doc.lower():
                refined_terms.append("profitable")
            if "loss" in doc.lower() or "losing" in doc.lower():
                refined_terms.append("loss")
            if "volatile" in doc.lower():
                refined_terms.append("volatile")

        if refined_terms:
            refined_query = f"{' '.join(refined_terms)} {ticker} {query}"
            hop2 = retrieve_trade_history(ticker, n_results=5)
            all_results.extend(hop2)

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for doc in all_results:
        if doc not in seen:
            seen.add(doc)
            unique.append(doc)

    return unique[:10]
