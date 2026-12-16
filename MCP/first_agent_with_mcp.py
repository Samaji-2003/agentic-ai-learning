"""LangChain agent that discovers tools from the local MCP math server.

Prerequisites:
        pip install langchain langchain-google-genai langgraph
        pip install langchain-mcp-adapters mcp python-dotenv

Set GOOGLE_API_KEY in .env, then run: python first_agent_with_mcp.py
"""
import os
import asyncio
import sys
from dotenv import load_dotenv
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

load_dotenv()

# Initialize Gemini with the API key loaded from .env.
from langchain.chat_models import init_chat_model

if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError("GOOGLE_API_KEY is not set. Add it to the .env file.")

model = init_chat_model("google_genai:gemini-3.5-flash-lite")


from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent


async def main():
    # Launch the local server with this Python environment.
    current_dir = os.path.dirname(os.path.abspath(__file__))
    server_path = os.path.join(current_dir, "mcp_math_server.py")

    client = MultiServerMCPClient(
        {
            "math": {
                "command": sys.executable,
                "args": [server_path],
                "transport": "stdio",
            },

        }
    )

    # Discover the tools exposed by the MCP server.
    tools = await client.get_tools()

    print("=" * 55)
    print("  🔌 MCP Agent — Tools discovered from MCP Server")
    print("=" * 55)
    print(f"\n📋 Found {len(tools)} tools from MCP server:\n")
    for t in tools:
        print(f"  🔧 {t.name}: {t.description[:60]}...")
    print()

    agent = create_agent(
        model,
        tools=tools,        
    )

    async def run_agent(question: str):
        print(f"🧑 User: {question}")
        print("-" * 50)

        result = await agent.ainvoke({
            "messages": [("user", question)]
        })

        for msg in result["messages"]:
            if msg.type == "human":
                continue
            elif msg.type == "ai":
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"🤖 Agent thinks → calling: {tc['name']}({tc['args']})")
                elif msg.content:
                    print(f"🤖 Agent answer: {msg.content}")
            elif msg.type == "tool":
                content = msg.content
                if isinstance(content, list):
                    texts = [item["text"] for item in content if isinstance(item, dict) and "text" in item]
                    content = ", ".join(texts) if texts else str(content)
                print(f"🔧 Tool result: {content}")

        print("=" * 55)
        print()

    # Run sample questions through the discovered tools.
    await run_agent("What is 42 + 58?")

    await run_agent("What is 15 multiplied by 8, then divided by 3?")

    await run_agent(
        "I have a rectangle with width 12 and height 7. "
        "What is its area, and what is the square root of that area?"
    )

    await run_agent("What is 100 divided by 0?")

    print("✅ MCP Agent demo complete!")
    print()
    print("📝 KEY TAKEAWAY:")
    print("   The agent code barely changed. What changed is WHERE")
    print("   the tools live. They moved from local @tool decorators")
    print("   to a shared MCP server that ANY AI app can use.")


if __name__ == "__main__":
    asyncio.run(main())