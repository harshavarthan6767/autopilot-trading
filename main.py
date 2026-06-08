import os
import sys
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents.crew import harvester, sentiment_analyst, quant_modeler, risk_officer
from agents.tasks import run_swarm
from execution.alpaca_trader import execute_trade

WATCHLIST = os.getenv("WATCHLIST", "AAPL,MSFT,NVDA").split(",")

# Logging setup
logger.add(
    "logs/bot_{time}.log",
    rotation="1 day",
    retention="30 days",
    level="INFO",
)
TRADE_JOURNAL = "logs/journal.csv"

# Create journal header if missing
if not os.path.exists(TRADE_JOURNAL):
    with open(TRADE_JOURNAL, "w") as f:
        f.write("timestamp,ticker,action,forecast_score,sentiment,notional,reasoning\n")


def log_trade(ticker, action, score, sentiment, notional, reasoning=""):
    from datetime import datetime
    line = f"{datetime.now().isoformat()},{ticker},{action},{score},{sentiment},{notional},\"{reasoning}\"\n"
    with open(TRADE_JOURNAL, "a") as f:
        f.write(line)


def main():
    logger.info("=== Autopilot cycle starting ===")
    for ticker in WATCHLIST:
        ticker = ticker.strip()
        logger.info(f"Processing {ticker}...")

        try:
            result = run_swarm(
                ticker, harvester, sentiment_analyst, quant_modeler, risk_officer
            )

            # Parse action and score from crew result
            action = "HOLD"
            score = 5.0
            result_str = str(result).upper()
            if "BUY" in result_str:
                action = "BUY"
            if "SELL" in result_str:
                action = "SELL"

            # Extract score from result if present
            import re
            score_match = re.search(r"(\d+\.?\d*)", result_str)
            if score_match:
                parsed = float(score_match.group(1))
                if 0 <= parsed <= 10:
                    score = parsed

            sentiment = "neutral"
            if "POSITIVE" in result_str:
                sentiment = "positive"
            elif "NEGATIVE" in result_str:
                sentiment = "negative"

            execute_trade(ticker, action, score)
            log_trade(ticker, action, score, sentiment, round(abs(score - 5) / 5 * 0.02 * 100000, 2))

        except Exception as e:
            logger.error(f"Error processing {ticker}: {e}")

    logger.info("=== Autopilot cycle complete ===")


if __name__ == "__main__":
    main()
