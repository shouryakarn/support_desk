"""SupportDesk AI - Conversation memory: LangGraph checkpointing in a local SQLite file.

A checkpointer saves the graph state (messages, current order, pending approval...) after
every node, grouped by THREAD. Every chat session has its own thread ID:
- API: the chat_sessions table maps session ID -> thread ID (app/sessions.py)
- CLI: one new thread per run of `python main.py --agent`

Because the checkpoints are in a file, conversations and pending approvals survive a
server restart. This file is NOT the business database: orders, tickets, refunds and
sales leads stay in MySQL.
"""

import sqlite3
import threading
import uuid

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from app import config

_checkpointer = None
_lock = threading.Lock()


def create_checkpointer(path):
    """1. Open (or create) the SQLite checkpoint file and its tables.

    check_same_thread=False: FastAPI runs requests in several threads; SqliteSaver
    serialises access to the connection with its own lock.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))
    saver.setup()
    return saver


def get_checkpointer():
    """2. The checkpointer shared by the whole process, created on first use from
    CHECKPOINT_DB_PATH (app/config.py 5). The tests point that at a temporary file."""
    global _checkpointer
    with _lock:
        if _checkpointer is None:
            _checkpointer = create_checkpointer(config.CHECKPOINT_DB_PATH)
        return _checkpointer


def close_checkpointer():
    """2a. Close the shared checkpoint file (server shutdown)."""
    global _checkpointer
    with _lock:
        if _checkpointer is not None:
            _checkpointer.conn.close()
            _checkpointer = None


def new_thread_id():
    """3. A unique, random LangGraph thread ID for a new conversation."""
    return uuid.uuid4().hex


def thread_config(thread_id, recursion_limit=None):
    """4. The LangGraph config that selects one conversation (thread)."""
    run_config = {"configurable": {"thread_id": thread_id}}
    if recursion_limit is not None:
        run_config["recursion_limit"] = recursion_limit
    return run_config


def read_state(checkpointer, thread_id):
    """5. The latest saved state of a thread as a dict ({} for a new or deleted thread)."""
    saved = checkpointer.get_tuple(thread_config(thread_id))
    return dict(saved.checkpoint["channel_values"]) if saved else {}


def read_conversation(checkpointer, thread_id):
    """5a. The readable messages of a conversation as (role, text) pairs.

    Tool calls and tool results are left out; they are internal steps of the agents.
    """
    conversation = []
    for message in read_state(checkpointer, thread_id).get("messages", []):
        if isinstance(message, (HumanMessage, AIMessage)) and message.text.strip():
            role = "customer" if isinstance(message, HumanMessage) else "assistant"
            conversation.append((role, message.text.strip()))
    return conversation


def is_waiting_for_approval(checkpointer, thread_id):
    """5b. True if the conversation is paused at a cancellation approval."""
    return bool(read_state(checkpointer, thread_id).get("pending_approval"))


def delete_thread(checkpointer, thread_id):
    """6. Delete every checkpoint of a conversation (its memory and any pending approval)."""
    checkpointer.delete_thread(thread_id)
