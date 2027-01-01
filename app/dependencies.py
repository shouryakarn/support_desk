"""SupportDesk AI - FastAPI dependencies shared by the routers.

FastAPI calls these automatically (Depends) before an endpoint runs:
- get_tool_context: JWT -> authenticated user + database session -> ToolContext
- get_agent_graph / get_checkpointer: the LangGraph workflow and its memory
"""

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

import memory
from app.database import get_db
from app.models import User
from app.security import get_current_user
from tools import ToolContext

# 1. How a failed tool result (tools.py error_code) becomes an HTTP status code
ERROR_STATUS = {
    "invalid_input": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "not_found": status.HTTP_404_NOT_FOUND,
    "not_eligible": status.HTTP_409_CONFLICT,
    "database_error": status.HTTP_503_SERVICE_UNAVAILABLE,
    "tool_error": status.HTTP_503_SERVICE_UNAVAILABLE,
}


def raise_for_tool_error(result):
    """2. Turn {"success": False, ...} into an HTTPException with a readable message."""
    if not result.get("success"):
        code = ERROR_STATUS.get(result.get("error_code"), status.HTTP_400_BAD_REQUEST)
        raise HTTPException(status_code=code, detail=result["error"])
    return result


def get_tool_context(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """3. The ToolContext for this request: the database session + the AUTHENTICATED user."""
    return ToolContext(db=db, user_id=user.id)


def get_agent_graph(request: Request):
    """4. The compiled multi-agent LangGraph workflow built once at startup (app/main.py 1c).
    The tests replace this dependency with a graph that uses a fake LLM."""
    graph = getattr(request.app.state, "agent_graph", None)
    if graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The AI assistant is not configured: GEMINI_API_KEY is missing on the server.",
        )
    return graph


def get_checkpointer():
    """5. The LangGraph checkpointer that stores the conversations (memory.py 2)."""
    return memory.get_checkpointer()
