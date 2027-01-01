"""SupportDesk AI - Shared test helpers: an isolated database, isolated checkpoints and a fake LLM.

Day 6: the fake LLM also plays the supervisor (its routing decisions) and records which
tools were bound for every agent call, so tests can check agent-specific tool binding.
"""

import atexit
import functools
import json
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field
from sqlalchemy import select

import agent
import memory
import seed
from app import config, database
from app.database import Base, SessionLocal
from app.models import Order, Ticket, User
from app.security import create_access_token
from tests import TEST_DATABASE_URL
from tools import ToolContext

# 1. The isolated test database. tests/__init__.py already pointed DATABASE_URL at it,
#    so app.database.engine IS the test engine; this is checked once more here.
ENGINE = database.engine
assert str(ENGINE.url) == str(database.make_engine(TEST_DATABASE_URL).url), "Tests must use the test database"
atexit.register(ENGINE.dispose)  # close pooled connections when the test run ends

# 1a. Day 5: the isolated checkpoint file (tests/__init__.py set CHECKPOINT_DB_PATH)
assert "supportdesk_db_test_" in str(config.CHECKPOINT_DB_PATH), "Tests must use a temporary checkpoint file"
atexit.register(memory.close_checkpointer)

# 2. Argon2 is slow on purpose. Hash each demo password once and reuse it in every test.
seed.hash_password = functools.lru_cache(maxsize=None)(seed.hash_password)


def clear_checkpoints():
    """Delete every saved conversation from the test checkpoint file."""
    checkpointer = memory.get_checkpointer()
    with checkpointer.lock:
        checkpointer.conn.execute("DELETE FROM checkpoints")
        checkpointer.conn.execute("DELETE FROM writes")
        checkpointer.conn.commit()


class DatabaseTestCase(unittest.TestCase):
    """3. Every test gets a fresh schema with the demo users and orders (seed.py)
    and an empty checkpoint store."""

    def setUp(self):
        Base.metadata.drop_all(ENGINE)
        Base.metadata.create_all(ENGINE)
        with SessionLocal() as db:
            seed.seed_database(db)

        self.db = SessionLocal()
        self.addCleanup(self.db.close)
        self.alice = self.db.scalars(select(User).where(User.email == "alice@example.com")).one()
        self.bob = self.db.scalars(select(User).where(User.email == "bob@example.com")).one()
        self.alice_ctx = ToolContext(db=self.db, user_id=self.alice.id, session_id="session-alice")
        self.bob_ctx = ToolContext(db=self.db, user_id=self.bob.id, session_id="session-bob")

        # 3a. No trace printing, no conversations left over from another test
        patcher = patch.object(agent, "TRACE_ENABLED", False)
        patcher.start()
        self.addCleanup(patcher.stop)
        printer = patch("builtins.print")  # hide "[agent] LLM call failed" and similar log lines
        printer.start()
        self.addCleanup(printer.stop)
        clear_checkpoints()

    def stored_order(self, order_id):
        """Read an order through a NEW session: proves the change was committed."""
        with SessionLocal() as db:
            return db.get(Order, order_id)

    def stored_tickets(self, user_id=None):
        with SessionLocal() as db:
            query = select(Ticket)
            if user_id is not None:
                query = query.where(Ticket.user_id == user_id)
            return list(db.scalars(query))

    def auth_headers(self, user):
        token, _ = create_access_token(user.id)
        return {"Authorization": f"Bearer {token}"}


# 4. A fake LangChain chat model (no API key, no network, no credits).
#    A classification without "tasks" routes to the agent of its category (supervisor.py 1a).
CLASSIFICATION = {"category": "operations", "intent": "order_tracking", "priority": "medium"}
KNOWLEDGE = {"category": "knowledge", "intent": "policy_question", "priority": "low"}
SALES = {"category": "sales", "intent": "bulk_purchase_inquiry", "priority": "medium"}
OTHER = {"category": "other", "intent": "small_talk", "priority": "low"}


def route(*agents, category=None):
    """A supervisor decision that sends the message to these agents, in this order."""
    return {"category": category or agents[0], "intent": "multi_part_request", "priority": "medium",
            "tasks": [{"agent": agent, "task": f"{agent} part of the request"} for agent in agents]}



class FakeLLM(BaseChatModel):
    """Returns scripted AIMessages for the agent node, in order.

    - Classification / routing requests (with_structured_output) are answered automatically
      with `classification` and do not use a scripted response. An Exception there is raised.
      A LIST gives one decision per customer turn (the last one is then reused).
    - sent_histories: the conversation sent on each AGENT call (without the system prompt).
    - sent_instructions: the system prompt sent on each agent call.
    - sent_tools: the tool names bound for each agent call (None = no tools: the supervisor).
    - An Exception in the responses is raised instead of returned.
    """

    responses: list = Field(default_factory=list)
    classification: Any = Field(default_factory=lambda: dict(CLASSIFICATION))
    sent_histories: list = Field(default_factory=list)
    sent_instructions: list = Field(default_factory=list)
    classification_inputs: list = Field(default_factory=list)
    bound_tools: list = Field(default_factory=list)
    sent_tools: list = Field(default_factory=list)

    @property
    def _llm_type(self):
        return "fake-support-llm"

    @property
    def agent_calls(self):
        return len(self.sent_histories)

    @property
    def classification_calls(self):
        return len(self.classification_inputs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.sent_instructions.append(messages[0].text if isinstance(messages[0], SystemMessage) else "")
        self.sent_histories.append([m for m in messages if not isinstance(m, SystemMessage)])
        self.sent_tools.append(kwargs.get("bound_tool_names"))
        if not self.responses:
            raise AssertionError("FakeLLM: no scripted response left")
        reply = self.responses.pop(0)
        if isinstance(reply, Exception):
            raise reply
        # a fresh copy each time, so the same scripted message can be used repeatedly
        return ChatResult(generations=[ChatGeneration(message=reply.model_copy(update={"id": None}))])

    def bind_tools(self, tools, **kwargs):
        """Like the real model: a new runnable bound to these tools (one per specialist)."""
        names = [tool["function"]["name"] for tool in tools]
        self.bound_tools.append(names)
        return self.bind(bound_tool_names=names)

    def with_structured_output(self, schema, **kwargs):
        def classify(prompt):
            self.classification_inputs.append(prompt.to_messages()[-1].text)
            decision = self.classification
            if isinstance(decision, list):
                decision = decision.pop(0) if len(decision) > 1 else decision[0]
            if isinstance(decision, Exception):
                raise decision
            return decision

        return RunnableLambda(classify)


def text_response(text):
    """An LLM message that only contains text (the agent is done)."""
    return AIMessage(content=text)


def call_response(*calls):
    """An LLM message that requests one or more tool calls, given as (name, args) pairs."""
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": f"call-{i}", "type": "tool_call"} for i, (name, args) in enumerate(calls)
    ])


_DEFAULT = object()


def fake_llm(*responses, classification=_DEFAULT):
    """A FakeLLM with these agent responses (classification: a dict, None or an Exception)."""
    llm = FakeLLM(responses=list(responses))
    if classification is not _DEFAULT:
        llm.classification = classification
    return llm


def make_graph(llm):
    """The real agent graph, with a fake LLM and the isolated test checkpointer."""
    return agent.build_graph(llm, memory.get_checkpointer())


def function_responses(messages):
    """Every tool result sent back to the LLM in a list of messages (name, id, parsed response)."""
    return [
        SimpleNamespace(name=m.name, id=m.tool_call_id, response=json.loads(m.content))
        for m in messages if isinstance(m, ToolMessage)
    ]


def message_texts(messages):
    """The readable texts of the customer and assistant messages."""
    return [m.text for m in messages if isinstance(m, (HumanMessage, AIMessage)) and m.text]
