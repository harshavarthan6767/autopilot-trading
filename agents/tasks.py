from crewai import Task, Crew, Process


def build_tasks(ticker, harvester, sentiment_analyst, quant_modeler, risk_officer):
    t1 = Task(
        description=(
            f"Fetch latest OHLCV, compute technical indicators, "
            f"and fetch macro data for {ticker}."
        ),
        expected_output="Structured dict with Close, RSI, MACD, BB_width, macro fields.",
        agent=harvester,
    )

    t2 = Task(
        description=(
            f"Get Reddit VADER score and FinBERT score for {ticker}. "
            "Aggregate into a unified sentiment signal."
        ),
        expected_output="Dict with compound VADER score, FinBERT label, and signal.",
        agent=sentiment_analyst,
    )

    t3 = Task(
        description=(
            f"Load ONNX LSTM and XGBoost models. Run inference on {ticker} data "
            "from Task 1. Output forecast score 0.0-10.0."
        ),
        expected_output="Float between 0.0 and 10.0 representing directional conviction.",
        agent=quant_modeler,
        context=[t1],
    )

    t4 = Task(
        description=(
            "Combine forecast score and sentiment signal. "
            "Apply Kelly Criterion with max 2% risk. "
            "Submit BUY if score > 7 and sentiment positive. "
            "Submit SELL if score < 3 and sentiment negative. "
            "Otherwise HOLD. Log decision with reasoning."
        ),
        expected_output="Trade action (BUY/SELL/HOLD), notional size, reasoning.",
        agent=risk_officer,
        context=[t2, t3],
    )

    return [t1, t2, t3, t4]


def run_swarm(ticker, harvester, sentiment_analyst, quant_modeler, risk_officer):
    tasks = build_tasks(ticker, harvester, sentiment_analyst, quant_modeler, risk_officer)
    crew = Crew(
        agents=[harvester, sentiment_analyst, quant_modeler, risk_officer],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
    )
    result = crew.kickoff()
    return result
