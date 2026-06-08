"""
RAG routing — determines which retrieval strategy to use per agent.
"""

from rag.retriever import retrieve_trade_history, retrieve_news_context, retrieve_sec_context


def route_retrieval(agent_role: str, ticker: str = "", sentiment: str = "") -> list[str]:
    """Route to the appropriate RAG retriever based on agent role."""
    role = agent_role.lower()

    if "harvester" in role:
        return retrieve_trade_history(ticker, n_results=5)

    elif "analyst" in role:
        trade_ctx = retrieve_trade_history(ticker, n_results=3)
        news_ctx = retrieve_news_context(sentiment, n_results=3)
        sec_ctx = retrieve_sec_context(ticker, n_results=2)
        return trade_ctx + news_ctx + sec_ctx

    elif "quant" in role or "modeler" in role:
        return retrieve_trade_history(ticker, n_results=10)

    elif "risk" in role or "officer" in role:
        trade_ctx = retrieve_trade_history(ticker, n_results=10)
        news_ctx = retrieve_news_context(sentiment, n_results=5)
        return trade_ctx + news_ctx

    return retrieve_trade_history(ticker, n_results=3)
