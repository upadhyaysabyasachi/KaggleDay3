# -------------------------------------------------
#  Interactive Persistent Chatbot
#  Conversations are saved to database and persist across restarts
# -------------------------------------------------
import os
from pathlib import Path
from dotenv import load_dotenv
import asyncio

# Load variables from .env (if the file exists)
if Path(".env").is_file():
    load_dotenv()
else:
    raise FileNotFoundError("'.env' file not found in the current directory.")

# Retrieve the key
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

print("entering google api key")
if GOOGLE_API_KEY:
    os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
    print("✅ Gemini API key loaded from .env")
else:
    print(
        "🔑 Missing key: 'GOOGLE_API_KEY' not found in .env. "
        "Add a line like:\n"
        "GOOGLE_API_KEY=your_actual_key_here"
    )

from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini
from google.adk.sessions import DatabaseSessionService
from google.adk.runners import Runner
from google.genai import types

print("✅ ADK components imported successfully.")

# Configuration
APP_NAME = "default"
USER_ID = "default"
MODEL_NAME = "gemini-2.5-flash-lite"
SESSION_ID = "persistent-chat-session"  # Consistent session ID for persistence

retry_config = types.HttpRetryOptions(
    attempts=5,
    exp_base=7,
    initial_delay=1,
    http_status_codes=[429, 500, 503, 504],
)

# Step 1: Create the LLM Agent
chatbot_agent = LlmAgent(
    model=Gemini(model="gemini-2.5-flash-lite", retry_options=retry_config),
    name="text_chat_bot",
    description="A text chatbot with persistent memory",
)

# Step 2: Set up DatabaseSessionService for persistent storage
# SQLite database will be created automatically
db_url = "sqlite:///my_agent_data.db"
session_service = DatabaseSessionService(db_url=db_url)

# Step 3: Create a new runner with persistent storage
runner = Runner(agent=chatbot_agent, app_name=APP_NAME, session_service=session_service)

# Helper functions
async def get_or_create_session(runner_instance: Runner, session_name: str):
    """Get existing session or create a new one."""
    app_name = runner_instance.app_name
    try:
        # Try to get existing session first
        session = await session_service.get_session(
            app_name=app_name, user_id=USER_ID, session_id=session_name
        )
        if session is None:
            raise ValueError("Session not found")
        print(f"📂 Resumed existing session: {session_name}")
        return session
    except Exception as e:
        # If session doesn't exist, create a new one
        try:
            session = await session_service.create_session(
                app_name=app_name, user_id=USER_ID, session_id=session_name
            )
            if session is None:
                raise ValueError("Failed to create session")
            print(f"✨ Created new session: {session_name}")
            return session
        except Exception as create_error:
            print(f"❌ Error creating session: {create_error}")
            raise

async def send_message(runner_instance: Runner, session_id: str, user_message: str):
    """Send a single message and get the response."""
    # Convert the query string to the ADK Content format
    query = types.Content(role="user", parts=[types.Part(text=user_message)])
    
    response_text = ""
    # Stream the agent's response asynchronously
    async for event in runner_instance.run_async(
        user_id=USER_ID, session_id=session_id, new_message=query
    ):
        # Check if the event contains valid content
        if event.content and event.content.parts:
            # Filter out empty or "None" responses before printing
            if (
                event.content.parts[0].text != "None"
                and event.content.parts[0].text
            ):
                text = event.content.parts[0].text
                response_text += text
                print(text, end="", flush=True)
    
    if response_text:
        print()  # New line after response
    return response_text

async def main():
    """Main interactive conversation loop."""
    print("\n" + "="*60)
    print("🤖 Persistent Chatbot - Conversations are saved to database")
    print("="*60)
    print(f"📁 Session ID: {SESSION_ID}")
    print(f"💾 Database: my_agent_data.db")
    print("\n💡 Type your messages below. Type 'quit', 'exit', or 'bye' to end.")
    print("   Your conversation will be saved and restored when you restart!\n")
    
    # Get or create the session (will resume if it exists)
    session = await get_or_create_session(runner, SESSION_ID)
    
    # Validate session
    if session is None:
        print("❌ Failed to get or create session. Exiting.")
        return
    
    # Use the session ID string directly (the session service uses this)
    # The run_async method accepts the session_id as a string
    session_id = SESSION_ID
    
    # Interactive conversation loop
    while True:
        try:
            # Get user input
            user_input = input("\nYou > ").strip()
            
            # Check for exit commands
            if user_input.lower() in ['quit', 'exit', 'bye', 'q']:
                print("\n👋 Goodbye! Your conversation has been saved.")
                break
            
            # Skip empty messages
            if not user_input:
                continue
            
            # Send message and get response
            print(f"{MODEL_NAME} > ", end="", flush=True)
            await send_message(runner, session_id, user_input)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye! Your conversation has been saved.")
            break
        except EOFError:
            print("\n\n👋 Goodbye! Your conversation has been saved.")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
            print("Please try again or type 'quit' to exit.")

# Run the async function
if __name__ == "__main__":
    print("✅ Persistent chatbot initialized!")
    print(f"   - Database: my_agent_data.db")
    print(f"   - Sessions will survive restarts!\n")
    asyncio.run(main())

