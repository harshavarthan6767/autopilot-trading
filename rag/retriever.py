from rag.ingest import get_or_create_collection


def retrieve_trade_history(ticker: str = "", n_results: int = 5) -> list[str]:
    """Retrieve recent trade history for a ticker from ChromaDB."""
    collection = get_or_create_collection()
    if collection.count() == 0:
        return ["No trade history available yet."]

    if ticker:
        results = collection.query(
            query_texts=[f"Trade history for {ticker}"],
            n_results=n_results,
            where={"ticker": ticker},
        )
    else:
        results = collection.query(
            query_texts=["Recent trades"],
            n_results=n_results,
        )

    docs = results.get("documents", [[]])[0]
    return docs if docs else ["No matching trade history found."]


def retrieve_news_context(sentiment: str = "", n_results: int = 3) -> list[str]:
    """Retrieve past news/sentiment context from ChromaDB."""
    collection = get_or_create_collection()
    if collection.count() == 0:
        return ["No news context available yet."]

    query = f"News sentiment {sentiment}" if sentiment else "Market sentiment"
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
    )
    docs = results.get("documents", [[]])[0]
    return docs if docs else ["No news context found."]


def retrieve_sec_context(ticker: str = "", n_results: int = 3) -> list[str]:
    """Retrieve past SEC filing context from ChromaDB."""
    collection = get_or_create_collection()
    if collection.count() == 0:
        return ["No SEC context available yet."]

    query = f"SEC filings {ticker}" if ticker else "SEC filings"
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where={"action": "SEC"},
    )
    docs = results.get("documents", [[]])[0]
    return docs if docs else ["No SEC context found."]
