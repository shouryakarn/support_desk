"""SupportDesk AI - /chat endpoints: the LangGraph agent behind an authenticated API.

One POST /chat request = one customer message, handled exactly like the CLI agent mode
by agent.run_turn (agent.py 16c): a NEW turn (supervisor -> specialist agents with their
tools -> final reply), or the RESUME of a turn paused at a cancellation approval (yes/no).
The user comes from the JWT; the conversation comes from the session's LangGraph thread.
"""

from fastapi import APIRouter, Depends, HTTPException, Response, status

import agent
import memory
from app.dependencies import get_agent_graph, get_checkpointer, get_tool_context
from app.schemas import ChatMessage, ChatRequest, ChatResponse, SessionDetail, SessionOut
from app.sessions import (
    MAX_SESSIONS_PER_USER,
    create_session,
    delete_session,
    get_session,
    list_sessions,
    session_lock,
)
from tools import ToolContext

router = APIRouter(prefix="/chat", tags=["Chat"])

SESSION_NOT_FOUND = HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")


def llm_http_error(result):
    """LLM problems become 429 (rate limit) or 503 (service problem) with a readable message."""
    code = status.HTTP_429_TOO_MANY_REQUESTS if result.error_status == 429 else status.HTTP_503_SERVICE_UNAVAILABLE
    return HTTPException(status_code=code, detail=result.reply)


@router.post("", response_model=ChatResponse)
def chat(request: ChatRequest, ctx: ToolContext = Depends(get_tool_context), graph=Depends(get_agent_graph)):
    """1. Send one message to the support agent. Omit session_id to start a new conversation."""
    # 1a. Find THIS user's session, or start a new one. Someone else's session ID -> 404.
    if request.session_id:
        session = get_session(ctx.db, ctx.user_id, request.session_id)
        if session is None:
            raise SESSION_NOT_FOUND
    else:
        session = create_session(ctx.db, ctx.user_id)
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"You already have {MAX_SESSIONS_PER_USER} chat sessions. Delete one to start a new chat.",
            )

    # 1b. One request at a time per session, so its memory never gets mixed up
    with session_lock(session.id):
        ctx.session_id = session.id  # binds approvals to this session (approval.py 3c, 5)
        # 1c. Run (or resume) the graph on this session's thread, as the authenticated user
        result = agent.run_turn(graph, session.thread_id, request.message.strip(), ctx)

    # 1d. The LLM failed: the turn was removed from memory, answer with a proper HTTP status
    if result.failed:
        raise llm_http_error(result)
    return ChatResponse(
        session_id=session.id,
        reply=result.reply,
        awaiting_approval=result.awaiting_approval,
        pending_order_id=result.pending_order_id,
        tools_used=result.tools_used,
        agents_used=result.agents_used,
        sources=result.sources,
    )


def session_messages(checkpointer, session):
    """The readable messages of a conversation, read from its checkpoints."""
    return [ChatMessage(role=role, text=text) for role, text in memory.read_conversation(checkpointer, session.thread_id)]


@router.get("/sessions", response_model=list[SessionOut])
def read_sessions(ctx: ToolContext = Depends(get_tool_context), checkpointer=Depends(get_checkpointer)):
    """2. Your own chat sessions (other users' sessions are never listed)."""
    return [
        SessionOut(session_id=s.id, created_at=s.created_at, message_count=len(session_messages(checkpointer, s)),
                   awaiting_approval=memory.is_waiting_for_approval(checkpointer, s.thread_id))
        for s in list_sessions(ctx.db, ctx.user_id)
    ]


@router.get("/sessions/{session_id}", response_model=SessionDetail)
def read_session(session_id: str, ctx: ToolContext = Depends(get_tool_context), checkpointer=Depends(get_checkpointer)):
    """3. The conversation history of one of your sessions."""
    session = get_session(ctx.db, ctx.user_id, session_id)
    if session is None:
        raise SESSION_NOT_FOUND
    messages = session_messages(checkpointer, session)
    return SessionDetail(session_id=session.id, created_at=session.created_at, message_count=len(messages),
                         awaiting_approval=memory.is_waiting_for_approval(checkpointer, session.thread_id),
                         messages=messages)


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_session(session_id: str, ctx: ToolContext = Depends(get_tool_context), checkpointer=Depends(get_checkpointer)):
    """4. Delete one of your sessions: its row, its checkpoints (memory) and any pending approval."""
    thread_id = delete_session(ctx.db, ctx.user_id, session_id)
    if thread_id is None:
        raise SESSION_NOT_FOUND
    memory.delete_thread(checkpointer, thread_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
