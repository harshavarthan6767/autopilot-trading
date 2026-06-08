import os
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

# DeepSeek V4 Pro via OpenAI-compatible SDK
llm = ChatOpenAI(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro"),
    openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
    openai_api_base=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    temperature=0.0,       # deterministic trading decisions
    max_tokens=2048,
)

# Agent 1: Market Data Harvester
harvester = Agent(
    role="Market Data Harvester",
    goal="Collect and structure real-time OHLCV and macro data for a given ticker.",
    backstory=(
        "A precision data engineer who transforms raw market feeds "
        "into clean, structured tables ready for quantitative analysis."
    ),
    llm=llm,
    verbose=True,
)

# Agent 2: Sentiment Analyst
sentiment_analyst = Agent(
    role="Alternative Intelligence Analyst",
    goal="Aggregate Reddit, RSS news, and FinBERT scores into a unified sentiment signal.",
    backstory=(
        "A behavioral finance specialist who reads the market's emotional temperature "
        "through social media, news, and corporate filings."
    ),
    llm=llm,
    verbose=True,
)

# Agent 3: Quantitative Modeler
quant_modeler = Agent(
    role="Quantitative Execution Modeler",
    goal="Load ONNX/XGBoost artifacts and output a directional forecast score 0.0-10.0.",
    backstory=(
        "A systematic quant who trusts models over intuition. Combines LSTM sequence "
        "forecasts with XGBoost residual corrections into a single conviction score."
    ),
    llm=llm,
    verbose=True,
)

# Agent 4: Portfolio Risk Officer (uses Think High for deeper reasoning)
llm_think_high = ChatOpenAI(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro"),
    openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
    openai_api_base=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    temperature=0.0,
    max_tokens=4096,
    reasoning_effort="high",
)

risk_officer = Agent(
    role="Portfolio Risk Officer",
    goal=(
        "Synthesize ML forecast score and sentiment signal. "
        "Calculate position size and submit trade to Alpaca."
    ),
    backstory=(
        "A risk-first portfolio manager who sizes positions using Kelly Criterion "
        "and never risks more than 2% of capital on a single trade."
    ),
    llm=llm_think_high,
    verbose=True,
)
