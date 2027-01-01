"""SupportDesk AI - Command-line entry point (the REST API is app/main.py).

Modes:
    python main.py            Classify and route one query (1 LLM call, structured output)
    python main.py --respond  Classify, route and reply to one query (2 LLM calls)
    python main.py --agent    Interactive multi-agent assistant in the terminal: log in, then chat
                              with the same LangGraph workflow that POST /chat uses

Other commands:
    python rag.py             Index the knowledge base (see rag.py)
    uvicorn app.main:app --reload   Start the REST API
"""

import getpass
import sys

from pydantic import ValidationError

import agent
import memory
import rag
from app import config
from llm import (
    classify_query,
    create_chat_model,
    get_support_response,
    is_api_key_configured,
    llm_error_message,
)

# 1. Settings. The .env file is loaded by app/config.py (GEMINI_API_KEY, GEMINI_MODEL, ...).
EXIT_COMMANDS = {"exit", "quit", "bye"}
ROUTES = {"knowledge": "Knowledge Agent", "operations": "Operations Agent", "sales": "Sales Agent"}


def create_llm():
    """2. Create the LangChain Gemini chat model, or exit with a clear message if the API key is missing."""
    if not is_api_key_configured(config.GEMINI_API_KEY):
        print("Error: GEMINI_API_KEY is not set. Add your key to the .env file.")
        sys.exit(1)
    return create_chat_model(config.GEMINI_API_KEY, config.GEMINI_MODEL)


def route_query(classification):
    """3. Classifier mode ROUTING (deterministic): the destination agent for a validated category."""
    return ROUTES.get(classification.category, "Fallback / Human Support")


def print_classification(classification, destination):
    """4. Display the classification and routing result in the terminal."""
    print("\nClassification:")
    print(f"Category: {classification.category}")
    print(f"Intent: {classification.intent}")
    print(f"Priority: {classification.priority}")
    print(f"\nRouting Destination: {destination}")


def run_classifier_mode(llm, want_reply):
    """5. Classify, validate and route one query, with an optional reply."""
    # 5a. Read the customer query from the terminal
    try:
        customer_query = input("Customer: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return
    if not customer_query:
        print("Error: Please enter a question.")
        return

    try:
        # 5b. LLM CALL: structured classification (llm.py 4), then deterministic routing (3)
        classification = classify_query(llm, customer_query)
        destination = route_query(classification)
        print_classification(classification, destination)

        # 5c. Optionally a second LLM CALL: the customer-facing reply (llm.py 5)
        if want_reply:
            answer = get_support_response(llm, customer_query)
            print(f"\nSupportDesk AI: {answer}")

    # 5d. Handle validation and API errors clearly.
    #     ValidationError must come before ValueError, because it is a subclass of ValueError.
    except ValidationError as error:
        print(f"Classification failed validation ({error.error_count()} error(s)):\n{error}")
    except ValueError as error:
        print(f"Error: {error}")  # empty or unparsable response from Gemini
    except Exception as error:
        print(llm_error_message(error))  # API errors (key, quota, server) and network problems


def prepare_knowledge_base():
    """6. Index new or changed knowledge base documents ONCE, before the conversation starts.

    Unchanged documents are skipped (rag.py 7), so this is fast after the first run. If it
    fails, the agent still starts: order tools keep working and knowledge searches return
    an error that the agent explains to the customer.
    """
    try:
        stats = rag.sync_knowledge_base()
    except Exception as error:
        print(f"  [rag] Warning: the knowledge base could not be prepared: {error}")
        return
    print(
        f"  [rag] Knowledge base ready: {stats['documents']} documents, {stats['total_chunks']} chunks "
        f"({stats['added']} newly indexed, {stats['removed']} removed)."
    )


def login_from_terminal():
    """7. Sign in with a customer account (the same accounts as the API).

    Returns the user ID, or None. The agent will only see this customer's data.
    """
    from app.database import SessionLocal
    from app.security import authenticate_user

    try:
        email = input("Email: ").strip()
        password = getpass.getpass("Password: ")
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    with SessionLocal() as db:
        user = authenticate_user(db, email, password)
        if user is None:
            print("Login failed: incorrect email or password.")
            return None
        print(f"Signed in as {user.full_name}.")
        return user.id


def run_agent_mode(llm):
    """8. A continuous conversation with the multi-agent LangGraph workflow."""
    from app.database import SessionLocal
    from tools import ToolContext

    # 8a. Log in, prepare the knowledge base, build the graph with the checkpointer, new thread
    try:
        config.require_database_url()
        user_id = login_from_terminal()
    except Exception as error:  # missing DATABASE_URL, MySQL not running, wrong credentials...
        print(f"Error: could not connect to the database: {error}")
        return
    if user_id is None:
        return
    prepare_knowledge_base()
    graph = agent.build_graph(llm, memory.get_checkpointer())
    thread_id = memory.new_thread_id()
    print("SupportDesk AI (supervisor + Knowledge, Operations and Sales agents). Type 'exit' to quit.")
    print("Demo orders: Alice has 101-106, Bob has 201-204. You can only see your own orders.")
    print("Ask about policies (Knowledge), your orders and refunds (Operations), or a bulk purchase (Sales).\n")

    while True:
        # 8b. Receive the customer's message
        try:
            message = input("Customer: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.lower() in EXIT_COMMANDS:
            print("SupportDesk AI: Goodbye!")
            break
        if not message:
            continue

        # 8c. One database session per message. The user ID comes from the login; the thread ID
        #     doubles as the session ID that approvals are bound to. run_turn starts a new turn,
        #     or resumes the graph if it is waiting for a yes/no (agent.py 16c).
        with SessionLocal() as db:
            ctx = ToolContext(db=db, user_id=user_id, session_id=thread_id)
            try:
                reply = agent.run_turn(graph, thread_id, message, ctx).reply
            except Exception as error:  # e.g. MySQL stopped while the agent was running
                reply = f"Unexpected error: {error}"
        print(f"SupportDesk AI: {reply}\n")
    memory.close_checkpointer()


def main():
    # 9a. Read the command-line flags (--respond is off by default: only ONE LLM call)
    args = sys.argv[1:]

    # 9b. Initialize the LangChain chat model
    llm = create_llm()

    # 9c. Run the selected mode
    if "--agent" in args:
        run_agent_mode(llm)
    else:
        run_classifier_mode(llm, want_reply="--respond" in args)


if __name__ == "__main__":
    main()
