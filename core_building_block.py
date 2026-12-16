
import os
from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model

if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError("GOOGLE_API_KEY is not set. Add it to the .env file.")

model = init_chat_model("google_genai:gemini-3.5-flash-lite")

from langchain_core.tools import tool
import math

@tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


@tool
def divide(a: float, b: float) -> str:
    """Divide one number by another."""
    if b == 0:
        return "Error: Cannot divide by zero"
    return str(a / b)


@tool
def square_root(number: float) -> str:
    """Calculate the square root of a non-negative number."""
    if number < 0:
        return "Error: Cannot take square root of a negative number"
    return str(math.sqrt(number))


# Combine all tools into a list
tools = [add, multiply, divide, square_root]


# Print available tools (helps learners see what the agent has access to)
print("=== Available Tools ===")
for t in tools:
    print(f"  • {t.name}: {t.description}")
print()



from langchain.agents import create_agent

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

        # 1. Human message = original user question
        if msg.type == "human":
            print(f"{step}. User asked:")
            print(f"   {msg.content}")
            step += 1

        # 2. AI message with tool_calls = agent decided to use a tool
        elif msg.type == "ai" and getattr(msg, "tool_calls", None):
            for tool_call in msg.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]

                print(f"{step}. Agent decision:")
                print(f"   I need to use the tool: {tool_name}")
                print(f"   Tool input: {tool_args}")
                step += 1

        # 3. Tool message = result returned by the tool
        elif msg.type == "tool":
            print(f"{step}. Tool observation:")
            print(f"   Tool returned: {msg.content}")
            step += 1

        # 4. Final AI message = final response to user
        elif msg.type == "ai" and msg.content:
            print(f"{step}. Final answer:")
            if isinstance(msg.content, list):
                text = "\n".join(
                    block.get("text", "")
                    for block in msg.content
                    if isinstance(block, dict) and block.get("text")
                )
            else:
                text = msg.content
            print(f"   {text}")
            step += 1

    print("=" * 60)

run_agent("What is 42 + 526?")

run_agent("What is 15 multiplied by 8, then divided by 3?")


run_agent(
    "I have a rectangle with width 12 and height 7. "
    "What is its area, and what is the square root of that area?"
)

run_agent("What is 100 divided by 0?")

print("✅ Agent demo complete! Next: try 03_search_agent.py")