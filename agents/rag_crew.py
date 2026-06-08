import os
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

from rag.prompt_builder import (
    build_harvester_prompt,
    build_analyst_prompt,
    build_quant_prompt,
    build_risk_prompt,
)
from rag.ingest import ingest_trade_journal

load_dotenv()

# DeepSeek V4 Pro (standard reasoning — Non-think)
llm = ChatOpenAI(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro"),
    openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
    openai_api_base=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    temperature=0.0,
    max_tokens=2048,
)

# DeepSeek V4 Pro (Think High — for Risk Officer only)
llm_think_high = ChatOpenAI(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro"),
    openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
    openai_api_base=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    temperature=0.0,
    max_tokens=4096,
    reasoning_effort="high",
)


def run_rag_swarm(ticker, market_data, sentiment_data, forecast_score,
                  action, notional, sentiment_signal):
    """RAG-augmented swarm with historical memory via ChromaDB."""

    # Refresh RAG index with latest journal entries
    ingest_trade_journal("logs/journal.csv")

    # Build RAG-augmented prompts
    h_prompt = build_harvester_prompt(ticker, market_data)
    a_prompt = build_analyst_prompt(ticker, sentiment_data)
    q_prompt = build_quant_prompt(ticker, forecast_score, market_data)
    r_prompt = build_risk_prompt(ticker, action, notional, forecast_score, sentiment_signal)

    harvester = Agent(
        role="Market Data Harvester",
        goal=h_prompt,
        backstory="Precision data engineer with memory of past cycles.",
        llm=llm,
        verbose=True,
    )

    analyst = Agent(
        role="Alternative Intelligence Analyst",
        goal=a_prompt,
        backstory="Behavioral analyst who remembers past sentiment patterns.",
        llm=llm,
        verbose=True,
    )

    quant = Agent(
        role="Quantitative Execution Modeler",
        goal=q_prompt,
        backstory="Systematic quant who learns from past forecast accuracy.",
        llm=llm,
        verbose=True,
    )

    risk = Agent(
        role="Portfolio Risk Officer",
        goal=r_prompt,
        backstory="Risk manager who never repeats the same losing pattern.",
        llm=llm_think_high,
        verbose=True,
    )

    t1 = Task(
        description=h_prompt,
        expected_output="Structured market summary with historical comparison.",
        agent=harvester,
    )
    t2 = Task(
        description=a_prompt,
        expected_output="Unified sentiment signal with SEC context.",
        agent=analyst,
    )
    t3 = Task(
        description=q_prompt,
        expected_output="Confidence-adjusted forecast score.",
        agent=quant,
        context=[t1],
    )
    t4 = Task(
        description=r_prompt,
        expected_output="Final action, adjusted notional, 2-sentence reasoning.",
        agent=risk,
        context=[t2, t3],
    )

    crew = Crew(
        agents=[harvester, analyst, quant, risk],
        tasks=[t1, t2, t3, t4],
        process=Process.sequential,
        verbose=True,
    )

    return crew.kickoff()
