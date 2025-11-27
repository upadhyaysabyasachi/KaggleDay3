# -------------------------------------------------
#  Interactive Persistent Chatbot with Session Compaction
#  Conversations saved + automatically summarized when long
# -------------------------------------------------
import os
from pathlib import Path
from dotenv import load_dotenv
import asyncio

# Load variables from .env
if Path(".env").is_file():
    load_dotenv()
else:
    raise FileNotFoundError("'.env' file not found in the current directory.")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
print("entering google api key")
if GOOGLE_API_KEY:
    os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
    print("Gemini API key loaded from .env")
else:
    print(
        "Missing key: 'GOOGLE_API_KEY' not found in .env. "
        "Add a line like:\n"
        "GOOGLE_API_KEY=your_actual_key_here"
    )

from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini
from google.adk.sessions import DatabaseSessionService
from google.adk.runners import Runner
from google.adk.apps.app import EventsCompactionConfig as CompactionConfig
from google.genai import types

print("ADK components imported successfully.")

# ========================================
# Configuration
# ========================================
APP_NAME = "default"
USER_ID = "default"
MODEL_NAME = "gemini-2.5-flash-lite"
SESSION_ID = "persistent-chat-session"

# Retry config for API resilience
retry_config = types.HttpRetryOptions(
    attempts=5,
    exp_base=7,
    initial_delay=1,
    http_status_codes=[429, 500, 503, 504],
)

# ========================================
# Session Compaction Setup
# ========================================
compaction_config = CompactionConfig(
    enabled=True,
    trigger="turn_count",           # Compact based on number of turns
    turn_count_threshold=10,        # Compact every 10 user messages
    summary_model="gemini-2.5-flash-lite",
    summary_prompt=(
        "Summarize the key points, decisions, and user preferences from this conversation. "
        "Keep it concise and structured."
    ),
)

# ========================================
# Step 1: Create LLM Agent with Compaction
# ========================================
chatbot_agent = LlmAgent(
    model=Gemini(model=MODEL_NAME, retry_options=retry_config),
    name="text_chat_bot_with_compaction",
    description="A persistent chatbot that auto-summarizes long conversations",
    compaction=compaction_config,  # This enables compaction
)

# ========================================
# Step 2: Database for Persistence
# ========================================
db_url = "sqlite:///my_agent_data.db"
session_service = DatabaseSessionService(db_url=db_url)

# ========================================
# Step 3: Runner with Persistence
# ========================================
runner = Runner(agent=chatbot_agent, app_name=APP_NAME, session_service=session_service)

# ========================================
# Helper: Get or Create Session
# ========================================
async def get_or_create_session(runner_instance: Runner, session_name: str):
    app_name = runner_instance.app_name
    try:
        session = await session_service.get_session(
            app_name=app_name, user_id=USER_ID, session_id=session_name
        )
        if session is None:
            raise ValueError("Session not found")
        print(f"Resumed existing session: {session_name}")
        return session
    except Exception:
        try:
            session = await session_service.create_session(
                app_name=app_name, user_id=USER_ID, session_id=session_name
            )
            if session is None:
                raise ValueError("Failed to create session")
            print(f"Created new session: {session_name}")
            return session
        except Exception as create_error:
            print(f"Error creating session: {create_error}")
            raise

# ========================================
# Helper: Send Message with Streaming
# ========================================
async def send_message(runner_instance: Runner, session_id: str, user_message: str):
    query = types.Content(role="user", parts=[types.Part(text=user_message)])
    response_text = ""

    async for event in runner_instance.run_async(
        user_id=USER_ID, session_id=session_id, new_message=query
    ):
        if event.content and event.content.parts:
            text = event.content.parts[0].text
            if text and text != "None":
                response_text += text
                print(text, end="", flush=True)

    if response_text:
        print()
    return response_text

# ========================================
# Helper: Check for Compaction Event (Post-Run)
# ========================================
async def check_for_compaction_event():
    print("\n" + "-"*60)
    print("Searching for Compaction Summary Event")
    print("-"*60)

    final_session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=SESSION_ID,
    )

    if not final_session or not final_session.events:
        print("No session events found.")
        return

    found_summary = False
    for event in final_session.events:
        if getattr(event, "actions", None) and event.actions.compaction:
            print("\nSUCCESS! Found Compaction Event:")
            print(f"  Author: {event.author}")
            print(f"  Summary: {event.content.parts[0].text}")
            found_summary = True
            break

    if not found_summary:
        print("\nNo compaction event found yet.")
        print("   → Keep chatting! Compaction triggers every 10 user messages.")

# ========================================
# Main Interactive Loop
# ========================================
async def main():
    print("\n" + "="*60)
    print("Persistent Chatbot with Auto-Compaction")
    print("="*60)
    print(f"Session ID: {SESSION_ID}")
