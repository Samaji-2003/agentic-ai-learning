"""
==========================================================
LangChain for AI Agents — Companion Code
==========================================================

This program demonstrates:
- How an AI Agent uses the ReAct pattern (Reason → Act → Observe)
- How to build an agent using LangChain's create_agent()

Prerequisites:
    pip install langchain langchain-google-genai langgraph python-dotenv

Setup:
  Create a .env file with:
    GOOGLE_API_KEY=your-google-api-key
==========================================================
"""

import os
from dotenv import load_dotenv

# Load the API key from the project .env file.
load_dotenv()


from langchain.chat_models import init_chat_model

if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError("GOOGLE_API_KEY is not set. Add it to the .env file.")

model = init_chat_model("google_genai:gemini-3.5-flash-lite")


from langchain_core.tools import tool
import math

# Register the calculations the agent can call.
@tool
def add(a: float, b: float) -> float:
    """
    Add two numbers together.
    The agent will use this when it detects an addition problem.
    """
    return a + b


@tool
def multiply(a: float, b: float) -> float:
    """
    Multiply two numbers together.
    Used for multiplication tasks.
    """
    return a * b


@tool
def divide(a: float, b: float) -> str:
    """
    Divide the first number by the second.
    Includes error handling for division by zero.
    """
    if b == 0:
        return "Error: Cannot divide by zero"
    return str(a / b)


@tool
def square_root(number: float) -> str:
    """
    Calculate the square root of a number.
    Includes error handling for negative inputs.
    """
    if number < 0:
        return "Error: Cannot take square root of a negative number"
    return str(math.sqrt(number))


tools = [add, multiply, divide, square_root]


print("=== Available Tools ===")
for t in tools:
    print(f"  • {t.name}: {t.description}")
print()


from langchain.agents import create_agent

# create_agent provides the model's tool-calling loop.
agent = create_agent(
    model=model,
    tools=tools,
)


def run_agent(question: str):
    """Run the agent and print a clean, beginner-friendly execution trace."""

    print(f"\n🧑 User: {question}")
    print("-" * 60)

    result = agent.invoke({
        "messages": [("user", question)]
    })

    print("🔎 Clean Agent Execution Trace")
    print("-" * 60)

    step = 1

    for msg in result["messages"]:

        if msg.type == "human":
            print(f"{step}. User asked:")
            print(f"   {msg.content}")
            step += 1

        elif msg.type == "ai" and getattr(msg, "tool_calls", None):
            for tool_call in msg.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]

                print(f"{step}. Agent decision:")
                print(f"   I need to use the tool: {tool_name}")
                print(f"   Tool input: {tool_args}")
                step += 1

        elif msg.type == "tool":
            print(f"{step}. Tool observation:")
            print(f"   Tool returned: {msg.content}")
            step += 1

        elif msg.type == "ai" and msg.content:
            print(f"{step}. Final answer:")
            print(f"   {msg.content}")
            step += 1

    print("=" * 60)

# Run sample questions through the agent.
run_agent("What is 42 + 58?")


run_agent("What is 15 multiplied by 8, then divided by 3?")


run_agent(
    "I have a rectangle with width 12 and height 7. "
    "What is its area, and what is the square root of that area?"
)


run_agent("What is 100 divided by 0?")


print("✅ Agent demo complete! Next: try 03_search_agent.py")