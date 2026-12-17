"""
Lesson: Your First Agent with the Agents SDK
==================================================
The Agents SDK makes it incredibly easy to build agents.
Just define an Agent with a model, name, and instructions, then run it.

Before running:
  pip install openai-agents python-dotenv
  Add this to the project .env file:
  GOOGLE_API_KEY=your-google-ai-studio-api-key
  (GEMINI_API_KEY is also accepted.)
"""
import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

env_file = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(env_file)

from agents import (
  Agent,
  AsyncOpenAI,
  OpenAIChatCompletionsModel,
  Runner,
  set_tracing_disabled,
)

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not api_key:
  raise RuntimeError(
    f"Gemini API key is not set. Add GEMINI_API_KEY or GOOGLE_API_KEY to {env_file}."
  )

set_tracing_disabled(True)
gemini_client = AsyncOpenAI(
  api_key=api_key,
  base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
gemini_model = OpenAIChatCompletionsModel(
  model="gemini-3.5-flash-lite",
  openai_client=gemini_client,
)

# ──────────────────────────────────────────────
# Step 1: Define an Agent
# ──────────────────────────────────────────────
# An Agent needs:
#   - name: a label for identification and tracing
#   - instructions: the system prompt that defines behavior
#   - model: LLM
agent = Agent(
    name="History Tutor",
    instructions="""You are a friendly history tutor. 
    You answer history questions clearly and concisely.
    Always include an interesting fun fact in your answers.""",
    model=gemini_model,
)

# ──────────────────────────────────────────────
# Step 2: Run the Agent
# ──────────────────────────────────────────────
async def main():
    questions = [
        "Who was the first president of the United States?",
        "What caused World War I?",
    ]

    for index, question in enumerate(questions, start=1):
        print(f"--- Question {index} ---")
        result = await Runner.run(agent, question)
        print(result.final_output)
        print()

    await gemini_client.close()
    print("You just built and ran your first Gemini-powered agent!")


if __name__ == "__main__":
    asyncio.run(main())