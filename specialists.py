"""SupportDesk AI - The three specialist agents: who does what, with which tools.

A specialist is plain CONFIGURATION: a title, its own prompt (prompts.py) and the ONLY tools
it may use. The same Python function runs all three (agent.py specialist_node) and the same
tools node executes their tool calls (agent.py tools_node). The same ONE Gemini chat model
powers all of them: only the prompt and the bound tools differ.

Tool permissions are enforced TWICE:
1. LLM side (6):     each agent's model is bound to ONLY that agent's tool definitions.
2. Backend side (7): the tools node refuses any tool the ACTIVE agent may not use, even if
                     the LLM sends that tool's name anyway. Binding alone is not security.
"""

from dataclasses import dataclass

from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field

from prompts import KNOWLEDGE_AGENT_PROMPT, OPERATIONS_AGENT_PROMPT, SALES_AGENT_PROMPT
from schemas import AgentName
from tools import TOOL_DEFINITIONS_BY_NAME


# 1. One specialist agent: its name (used in the state and the graph), title, prompt and tools
@dataclass(frozen=True)
class Specialist:
    name: str
    title: str
    prompt: str
    tools: tuple[str, ...]

    @property
    def node(self):
        """The name of this agent's node in the graph, e.g. "operations_agent"."""
        return f"{self.name}_agent"


# 2. The three specialists. The supervisor has NO business tools at all (supervisor.py).
SPECIALISTS = {
    "knowledge": Specialist(
        name="knowledge", title="Knowledge Agent", prompt=KNOWLEDGE_AGENT_PROMPT,
        tools=("search_knowledge_base",),
    ),
    "operations": Specialist(
        name="operations", title="Operations Agent", prompt=OPERATIONS_AGENT_PROMPT,
        tools=("get_order_status", "check_cancellation_eligibility", "cancel_order",
               "get_refund_status", "create_ticket"),
    ),
    "sales": Specialist(
        name="sales", title="Sales Agent", prompt=SALES_AGENT_PROMPT,
        tools=("create_sales_lead", "get_lead_status"),
    ),
}


# 3. The handoff tool: a CONTROL tool every specialist has. It touches no data; it asks the
#    supervisor to give part of the request to another specialist (supervisor.py 5).
HANDOFF_TOOL = "handoff_to_agent"


class HandoffArgs(BaseModel):
    agent: AgentName = Field(description="The specialist that should handle this part: knowledge, operations or sales.")
    task: str = Field(min_length=1, max_length=300, description="What that agent should do, in one sentence.")


def _handoff_placeholder(agent, task):
    """Never called: the tools node handles handoffs itself (agent.py 9a)."""
    raise NotImplementedError


# 4. The handoff tool's definition, in the same format as the business tools (tools.py 14c)
HANDOFF_DEFINITION = convert_to_openai_tool(StructuredTool.from_function(
    func=_handoff_placeholder, name=HANDOFF_TOOL, args_schema=HandoffArgs,
    description=(
        "Give part of the customer's request to another specialist when it needs that agent's tools: "
        "knowledge = company policies and FAQs; operations = the customer's orders, cancellations, refunds "
        "and support tickets; sales = purchase inquiries and sales leads. Then answer your own part."
    ),
))


def tool_definitions(name):
    """5. The tool definitions one specialist's LLM is allowed to see: its own tools + handoff."""
    return [TOOL_DEFINITIONS_BY_NAME[tool] for tool in SPECIALISTS[name].tools] + [HANDOFF_DEFINITION]


def bind_specialist_models(llm):
    """6. LangChain tool binding: ONE chat model -> three bound models, each with different tools.

    Returns {"knowledge": model, "operations": model, "sales": model}.
    """
    return {name: llm.bind_tools(tool_definitions(name)) for name in SPECIALISTS}


def is_tool_allowed(agent_name, tool_name):
    """7. BACKEND permission check: may this agent run this tool? (None = no active agent = never)."""
    specialist = SPECIALISTS.get(agent_name)
    return specialist is not None and (tool_name in specialist.tools or tool_name == HANDOFF_TOOL)
