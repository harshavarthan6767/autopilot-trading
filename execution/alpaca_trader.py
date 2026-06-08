from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, ClosePositionRequest
from alpaca.trading.enums import OrderSide, TimeInForce
import os
from loguru import logger

client = TradingClient(
    os.getenv("ALPACA_API_KEY"),
    os.getenv("ALPACA_SECRET_KEY"),
    paper=True,  # flip to False for live trading
)


def get_portfolio_value() -> float:
    """Get current portfolio value from Alpaca."""
    account = client.get_account()
    return float(account.portfolio_value)


def kelly_position_size(
    win_rate: float, avg_win: float, avg_loss: float, max_risk: float = 0.02
) -> float:
    """Kelly Criterion: f* = (bp - q) / b. Capped at max_risk (2%)."""
    if avg_loss == 0:
        return 0.0
    b = avg_win / avg_loss
    q = 1 - win_rate
    kelly = (b * win_rate - q) / b
    return min(max(kelly, 0), max_risk)


def execute_trade(ticker: str, action: str, forecast_score: float):
    """Execute a trade via Alpaca paper API based on agent decision."""
    portfolio = get_portfolio_value()
    base_risk = 0.02
    conviction = (forecast_score - 5) / 5  # -1.0 to +1.0
    notional = portfolio * base_risk * abs(conviction)
    notional = round(max(notional, 1.0), 2)

    if action == "BUY":
        order = MarketOrderRequest(
            symbol=ticker,
            notional=notional,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
        )
        result = client.submit_order(order)
        logger.info(f"BUY {ticker} | ${notional:.2f} | id={result.id}")

    elif action == "SELL":
        try:
            client.close_position(ticker)
            logger.info(f"SELL/CLOSE {ticker}")
        except Exception as e:
            logger.warning(f"No open position for {ticker}: {e}")

    else:
        logger.info(f"HOLD {ticker} - no trade submitted")
