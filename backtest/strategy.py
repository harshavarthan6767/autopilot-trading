import backtrader as bt
import yfinance as yf


class HybridMLStrategy(bt.Strategy):
    """Backtrader strategy stub. Replace mock_forecast with actual ONNX inference."""

    params = dict(forecast_threshold_buy=7.0, forecast_threshold_sell=3.0)

    def __init__(self):
        self.order = None

    def mock_forecast(self) -> float:
        """Replace with real ONNX inference in production."""
        import random
        return random.uniform(0, 10)

    def next(self):
        if self.order:
            return
        score = self.mock_forecast()
        if score > self.params.forecast_threshold_buy and not self.position:
            self.order = self.buy()
        elif score < self.params.forecast_threshold_sell and self.position:
            self.order = self.sell()

    def notify_order(self, order):
        if order.status in [order.Completed, order.Canceled, order.Margin]:
            self.order = None


def run_backtest(ticker: str = "AAPL", start: str = "2020-01-01"):
    """Run a full backtest with sharpe, drawdown, and returns analyzers."""
    data_df = yf.download(ticker, start=start, auto_adjust=True)
    data_df.columns = [c.lower() for c in data_df.columns]

    data_feed = bt.feeds.PandasData(dataname=data_df)
    cerebro = bt.Cerebro()
    cerebro.adddata(data_feed)
    cerebro.addstrategy(HybridMLStrategy)
    cerebro.broker.setcash(100_000)
    cerebro.broker.setcommission(0.001)  # 0.1% per trade
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")

    print(f"Starting portfolio: ${cerebro.broker.getvalue():,.2f}")
    results = cerebro.run()
    strat = results[0]
    print(f"Final portfolio:   ${cerebro.broker.getvalue():,.2f}")
    print(f"Sharpe Ratio:      {strat.analyzers.sharpe.get_analysis()}")
    print(f"Max Drawdown:      {strat.analyzers.drawdown.get_analysis()}")
    cerebro.plot(style="candlestick")
