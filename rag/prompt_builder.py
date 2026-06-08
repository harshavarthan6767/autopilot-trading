"""
Prompt builders — construct RAG-augmented prompts for each agent.
Context from ChromaDB is injected inline so DeepSeek sees historical memory.
"""


def build_harvester_prompt(ticker: str, market_data: dict) -> str:
    return (
        f"Analyze {ticker} market data for today's trading cycle.\n\n"
        f"Current market data:\n{market_data}\n\n"
        f"Show: current price, RSI, MACD signal, BB width (volatility), "
        f"and any material changes from recent history. "
        f"Structure output as a clean dict for downstream agents."
    )


def build_analyst_prompt(ticker: str, sentiment_data: dict) -> str:
    return (
        f"Fuse all alternative intelligence signals for {ticker}.\n\n"
        f"Sentiment data:\n{sentiment_data}\n\n"
        f"Cross-reference VADER (Reddit), FinBERT (news), and any SEC filing "
        f"indicators. Output a unified signal: buy/sell/neutral with confidence."
    )


def build_quant_prompt(ticker: str, forecast_score: float, market_data: dict) -> str:
    return (
        f"Interpret the quantitative model output for {ticker}.\n\n"
        f"Forecast score: {forecast_score}/10.0\n\n"
        f"Market context:\n{market_data}\n\n"
        f"Compare this score against past forecast accuracy. "
        f"Is the model confident? Adjust score if context suggests over/underconfidence. "
        f"Output final directional score 0.0-10.0."
    )


def build_risk_prompt(ticker: str, action: str, notional: float,
                      forecast_score: float, sentiment_signal: str) -> str:
    return (
        f"Final risk assessment for {ticker}.\n\n"
        f"Proposed action: {action}\n"
        f"Proposed notional: ${notional:.2f}\n"
        f"ML forecast: {forecast_score}/10.0\n"
        f"Sentiment signal: {sentiment_signal}\n\n"
        f"Review trade history patterns for {ticker}. "
        f"Does this setup resemble past winners or losers? "
        f"Confirm position sizing or adjust. "
        f"Output: action (BUY/SELL/HOLD), final notional, 2-sentence reasoning."
    )
