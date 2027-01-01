"""SupportDesk AI - The FastAPI application (the REST API entry point).

Start the server from the project folder:
    uvicorn app.main:app --reload
Then open the interactive docs (Swagger UI): http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy.exc import OperationalError, SQLAlchemyError

import agent
import memory
import rag
from app import config
from app.routers import auth, chat, orders, refunds, sales, tickets
from llm import create_chat_model, is_api_key_configured


@asynccontextmanager
async def lifespan(app: FastAPI):
    """1. Runs once at startup (before the first request) and once at shutdown."""
    # 1a. Fail fast with a clear message if required settings are missing
    config.require_database_url()
    config.require_jwt_secret()

    # 1b. RAG: index new or changed knowledge base documents once (never per request)
    try:
        stats = rag.sync_knowledge_base()
        print(f"  [rag] Knowledge base ready: {stats['total_chunks']} chunks ({stats['added']} newly indexed).")
    except Exception as error:
        print(f"  [rag] Warning: the knowledge base could not be prepared: {error}")

    # 1c. Open the checkpoint file (conversation memory), then build ONE LangChain chat model
    #     and ONE compiled LangGraph workflow (supervisor + three specialists) for the whole
    #     server. Without a Gemini key, /chat answers 503 (the other endpoints keep working).
    checkpointer = memory.get_checkpointer()
    print(f"  [memory] Conversation checkpoints: {config.CHECKPOINT_DB_PATH}")
    app.state.agent_graph = None
    if is_api_key_configured(config.GEMINI_API_KEY):
        llm = create_chat_model(config.GEMINI_API_KEY, config.GEMINI_MODEL)
        app.state.agent_graph = agent.build_graph(llm, checkpointer)
    else:
        print("  [chat] Warning: GEMINI_API_KEY is not set; /chat will return 503.")
    yield
    # 1d. Shutdown: close the checkpoint file
    memory.close_checkpointer()


# 2. The application. Swagger UI is served at /docs, ReDoc at /redoc.
app = FastAPI(
    title="SupportDesk AI API",
    version="6.0.0",
    description=(
        "Multi-agent customer support (LangChain + LangGraph): a supervisor routes each message to a "
        "Knowledge, Operations or Sales agent. JWT authentication, MySQL orders, tickets, simulated "
        "refunds and sales leads, a RAG knowledge base and persistent chat memory. "
        "No real payments are made. "
        "Log in with the **Authorize** button "
        "(demo: alice@example.com / AlicePass123!)."
    ),
    lifespan=lifespan,
)

# 3. Routers: one file per area of the API (app/routers/)
app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(orders.router)
app.include_router(tickets.router)
app.include_router(refunds.router)
app.include_router(sales.router)  # read-only sales leads


# 4. Database errors that reach this point become readable JSON instead of a stack trace.
#    (get_db has already rolled the transaction back.)
@app.exception_handler(OperationalError)
def database_unavailable(_request: Request, error: OperationalError):
    print(f"  [db] Operational error: {error!r}")
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "The database is unavailable. Please try again later."},
    )


@app.exception_handler(SQLAlchemyError)
def database_error(_request: Request, error: SQLAlchemyError):
    print(f"  [db] Database error: {error!r}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "A database error occurred. Your request was not saved."},
    )


@app.get("/health", tags=["Health"])
def health():
    """5. Public: confirms the server is running (no login needed)."""
    return {"status": "ok"}
