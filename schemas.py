"""SupportDesk AI - LLM output schemas (Pydantic) and the shared LangGraph state.

- CustomerQuery / RoutingDecision: the STRUCTURED OUTPUT Gemini must return (1-4).
- PendingApproval: a cancellation waiting for the customer's yes/no (5).
- SupportState: the state shared by the supervisor and all specialist agents (6).
(The API request/response models are in app/schemas.py.)
"""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class CustomerQuery(BaseModel):
    """1. The classification Gemini must return for a customer query."""

    # 1a. Which department should handle the query ("other" = unsupported or unrelated)
    category: Literal["knowledge", "operations", "sales", "other"] = Field(
        description="The department that should handle the query."
    )

    # 1b. A short snake_case label for what the customer wants, e.g. "order_tracking"
    intent: str = Field(
        min_length=1,
        description="A short snake_case label for the customer's goal, e.g. order_tracking.",
    )

    # 1c. How urgent the query is
    priority: Literal["low", "medium", "high"] = Field(
        description="How urgent the query is."
    )


# 2. The agents the supervisor can route to (specialists.py describes each one)
AgentName = Literal["knowledge", "operations", "sales"]


class RoutedTask(BaseModel):
    """3. One piece of work the supervisor gives to one specialist agent."""

    agent: AgentName = Field(description="The specialist agent that should do this part of the request.")
    task: str = Field(min_length=1, max_length=300, description="A short description of this part of the request.")


class RoutingDecision(CustomerQuery):
    """4. The supervisor's structured decision = the classification + a routing plan.

    ONE structured LLM call gives both, so classification and routing never cost two calls.
    An empty task list means no specialist is needed (greetings, small talk, unrelated requests).
    """

    tasks: list[RoutedTask] = Field(
        default_factory=list,
        description="The specialist agents needed, in the order they should work (usually just one).",
    )


class PendingApproval(BaseModel):
    """5. An action that is waiting for the customer's explicit yes/no (approval.py).

    It is stored in the graph state as a dict (model_dump) and validated again with this
    model whenever it is used.
    """

    # 5a. The action waiting for approval, tied to one specific order
    action: Literal["cancel_order"]
    order_id: str

    # 5b. Also tied to the authenticated user and the chat session that asked.
    #     An approval can only be used by that same user, in that same session.
    user_id: int
    session_id: str

    # 5c. The refund that cancelling would initiate (None for an unpaid order), shown in the question
    refund_amount: str | None = None

    # 5d. The agent that asked for the approval. Only the Operations Agent may (approval.py 5)
    requested_by: Literal["operations"] = "operations"


class SupportState(TypedDict, total=False):
    """6. The LangGraph state, shared by the supervisor and every specialist agent.

    The checkpointer saves it after every node, so it must only hold plain data (no database
    sessions, no user identity: the trusted ToolContext travels separately as runtime context).
    """

    # 6a. The conversation. add_messages APPENDS new messages instead of replacing the list
    #     (and removes the ones a node returns as RemoveMessage, used for failed turns).
    #     All agents share it, so the conversation continues when the customer changes topic.
    messages: Annotated[list[AnyMessage], add_messages]

    # 6b. The supervisor's classification of the latest customer message
    query: str | None          # the latest customer message
    category: str | None
    intent: str | None
    priority: str | None

    # 6c. What is being discussed (kept between turns, so "cancel it" still works)
    current_order_id: str | None
    current_lead_id: str | None   # the sales lead most recently created or tracked

    # 6d. Multi-agent coordination for the current turn
    pending_tasks: list[dict]     # tasks still to do: {"agent", "task", "requested_by"}
    completed_tasks: list[dict]   # tasks done: {"agent", "task", "report"}
    active_agent: str | None      # the specialist working right now (None = the supervisor)
    active_task: str | None       # what the active agent was asked to do
    agent_runs: int               # specialist runs in this turn (bounded by supervisor.MAX_AGENT_RUNS)
    handoff_count: int            # agent-to-agent handoffs in this turn (bounded by supervisor.MAX_HANDOFFS)

    # 6e. What happened during the current turn
    turn_start: int            # index of this turn's customer message in "messages"
    tool_results: list[dict]   # every tool call of this turn: {"agent", "tool", "args", "result"}
    iteration_count: int       # LLM calls of the ACTIVE agent (bounded by agent.MAX_ITERATIONS)
    reply: str | None          # the text shown to the customer at the end of the turn
    error: dict | None         # {"message", "status"} when the LLM failed (see llm.py 6b)

    # 6f. Human-in-the-loop: the cancellation waiting for approval (PendingApproval as a dict)
    pending_approval: dict | None
