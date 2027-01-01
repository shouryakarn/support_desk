"""SupportDesk AI - Chat sessions, isolated per user (stored in MySQL).

A chat session is a row in chat_sessions (app/models.py 5): its public ID, its owner and
the LangGraph thread ID under which the checkpointer (memory.py) keeps its memory.

Isolation: every lookup filters by the authenticated user's ID. Someone else's session ID
returns None (-> 404), exactly as if it did not exist.

The session rows (MySQL) and the conversations (checkpoint file) both survive a restart.
"""

import secrets
import threading

from sqlalchemy import func, select

from app.models import ChatSession
from memory import new_thread_id

MAX_SESSIONS_PER_USER = 20

_locks = {}
_locks_guard = threading.Lock()


def create_session(db, user_id):
    """1. Start a new, empty conversation for this user with a fresh thread ID (None if at the limit)."""
    count = db.scalar(select(func.count()).select_from(ChatSession).where(ChatSession.user_id == user_id))
    if count >= MAX_SESSIONS_PER_USER:
        return None
    session = ChatSession(id=secrets.token_urlsafe(16), user_id=user_id, thread_id=new_thread_id())
    db.add(session)
    db.commit()
    db.refresh(session)  # load created_at from the database
    return session


def get_session(db, user_id, session_id):
    """2. Return the session ONLY if it belongs to this user; otherwise None."""
    return db.scalars(
        select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == user_id)
    ).first()


def list_sessions(db, user_id):
    """3. Every session of this user (never anyone else's), oldest first."""
    query = select(ChatSession).where(ChatSession.user_id == user_id).order_by(ChatSession.created_at, ChatSession.id)
    return list(db.scalars(query))


def delete_session(db, user_id, session_id):
    """4. Delete a session if it belongs to this user. Returns its thread ID, or None."""
    session = get_session(db, user_id, session_id)
    if session is None:
        return None
    thread_id = session.thread_id
    db.delete(session)
    db.commit()
    with _locks_guard:
        _locks.pop(session_id, None)
    return thread_id


def session_lock(session_id):
    """5. Only one request at a time may use a session, so its memory cannot get mixed up.

    (These locks work inside ONE server process: see README "Current limitations".)
    """
    with _locks_guard:
        return _locks.setdefault(session_id, threading.Lock())
