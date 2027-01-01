"""SupportDesk AI - The multi-agent workflow (LangGraph): a supervisor + three specialist agents.

Every box is a NODE (a plain Python function: it reads the shared state and returns only the
fields it changes). Arrows are EDGES; "-?->" are CONDITIONAL edges (routing functions, 14):

    START -> supervisor -?-> dispatch -?-> knowledge_agent / operations_agent / sales_agent
                                ^   |              |  ^
                                |   |   tool calls v  | (ReAct loop, at most MAX_ITERATIONS per agent)
                                |   |            tools -?-> ask_approval -> human_approval (interrupt)
                                |   |                                          |
                                +---+---- agent finished: next task -----------+ (yes / no)
                                    +-?-> final_response -> END

Where the LLM is called (everything else in this file is deterministic Python):
- supervisor_node (6)       -> supervisor.route_request: classify + plan the agents (structured output)
- specialist_node (8)       -> the active agent's model with its own tools: answer OR request tools
- final_response_node (10)  -> supervisor.direct_reply / supervisor.consolidate (only when needed)

Two kinds of data flow through the graph:
- state (schemas.SupportState): conversation + coordination data. The checkpointer (memory.py)
  saves it after every node, per thread (= one chat session).
- runtime.context (tools.ToolContext): database session + AUTHENTICATED user + chat session.
  Built by the backend for every request; never saved in the state and never written by the LLM.
"""

import json
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

import approval
import memory
import supervisor
from llm import AGENT_TEMPLATE, classification_input, error_info, llm_error_message
from prompts import SHARED_AGENT_RULES
from schemas import PendingApproval, SupportState
from specialists import HANDOFF_TOOL, SPECIALISTS, bind_specialist_models, is_tool_allowed
from tools import APPROVAL_REQUIRED_TOOLS, TOOL_REGISTRY, ToolContext, error_result, execute_tool

# 1. Workflow settings (safety limits and fixed replies)
MAX_ITERATIONS = 5          # most LLM calls allowed for ONE agent on one task
RECURSION_LIMIT = 60        # LangGraph's own safety net: most node runs allowed for one invoke
TRACE_ENABLED = True        # print the Action / Observation steps (the tests turn this off)
DUPLICATE_GUARDED_TOOLS = {"search_knowledge_base", "create_ticket", "create_sales_lead"}  # never repeated in a turn
FALLBACK_REPLY = "Sorry, I could not generate a response. Please try again."
LIMIT_REPLY = "Sorry, I could not finish this request. Please try rephrasing it, or ask for a human agent."


# ---------------------------------------------------------------------------
# Small helpers used by the nodes
# ---------------------------------------------------------------------------


def trace(message):
    """2. Print one step of the workflow, so you can watch the agents work in the server log."""
    if TRACE_ENABLED:
        print(f"  [agent] {message}")


def describe_result(name, result):
    """2a. Shorten a tool result for the trace. Knowledge base results show sources, not full text."""
    if name == "search_knowledge_base" and result.get("success"):
        if not result["found"]:
            return "no relevant chunks found"
        return ", ".join(f"{hit['source']} [{hit['similarity']:.2f}]" for hit in result["results"])
    return result


def build_instructions(state, specialist):
    """3. Build one specialist's system prompt (what is sent to the LLM as instructions).

    Receives: the shared state and the Specialist (specialists.py).
    Returns:  shared rules + the agent's own prompt + what the state knows (its task, other
              agents' answers, the supervisor's classification, the order and lead discussed).
    """
    parts = [SHARED_AGENT_RULES, specialist.prompt]
    if state.get("active_task"):
        parts.append(f"Your task in this request: {state['active_task']}")
    done = [task for task in state.get("completed_tasks", []) if task.get("report")]
    if done:
        parts.append("Already answered by other agents in this request (do not repeat it):\n" + "\n".join(
            f"- {SPECIALISTS[task['agent']].title}: {task['report']}" for task in done))
    if state.get("category"):
        parts.append(f"Supervisor classification of the latest message: category={state['category']}, "
                     f"intent={state['intent']}.")
    if state.get("current_order_id"):
        parts.append(f"Order most recently discussed: #{state['current_order_id']}.")
    if state.get("current_lead_id"):
        parts.append(f"Sales lead most recently discussed: {state['current_lead_id']}.")
    return "\n\n".join(parts)


def find_duplicate(tool_results, name, args):
    """4. The earlier successful result of the SAME tool call in this turn, or None.

    Stops a second agent (or the same agent) from creating a ticket or a lead twice, or
    repeating an identical knowledge search.
    """
    if name not in DUPLICATE_GUARDED_TOOLS:
        return None
    for record in tool_results:
        if record["tool"] == name and record["args"] == args and record["result"].get("success"):
            return record["result"]
    return None


def finish_task(state, report):
    """5. The active specialist is done: store its answer ("report") and give control back."""
    task = {"agent": state["active_agent"], "task": state.get("active_task"), "report": report}
    trace(f"{SPECIALISTS[state['active_agent']].title} finished its task")
    return {"completed_tasks": [*state.get("completed_tasks", []), task], "active_agent": None}


# ---------------------------------------------------------------------------
# Nodes. Each one receives the state and returns ONLY the fields it changes.
# ---------------------------------------------------------------------------


def supervisor_node(state, llm):
    """6. SUPERVISOR: classify and route the new customer message (ONE structured LLM call).

    An invalid decision is not fatal: the plan stays empty and the supervisor answers by
    itself (10). An API error (quota, network...) -> handle_error.
    """
    # 6a. The latest customer message, and the previous assistant reply as context
    messages = state["messages"]
    query = messages[-1].text
    previous = next((m.text for m in reversed(messages[:-1]) if isinstance(m, AIMessage) and m.text), None)

    # 6b. Start a fresh turn. current_order_id / current_lead_id are kept on purpose ("cancel it").
    #     A new turn only starts when no approval is waiting (run_turn, 16d), so an old one is dropped.
    update = {"turn_start": len(messages) - 1, "query": query, "tool_results": [], "iteration_count": 0,
              "reply": None, "error": None, "category": None, "intent": None, "priority": None,
              "pending_approval": None, "pending_tasks": [], "completed_tasks": [], "active_agent": None,
              "active_task": None, "agent_runs": 0, "handoff_count": 0}

    # 6c. LLM CALL: classification + routing plan (schemas.RoutingDecision)
    try:
        decision = supervisor.route_request(llm, classification_input(query, previous))
    except ValueError as error:  # also covers pydantic.ValidationError and OutputParserException
        trace(f"Invalid routing decision, the supervisor answers itself: {error}")
        return update
    except Exception as error:
        return {**update, "error": error_info(error)}

    # 6d. BACKEND: turn the decision into a task list (at most one task per agent)
    tasks = supervisor.plan_tasks(decision, query)
    trace(f"Supervisor: {decision.category} / {decision.intent} -> {supervisor.describe_plan(tasks)}")
    return {**update, "category": decision.category, "intent": decision.intent,
            "priority": decision.priority, "pending_tasks": tasks}


def dispatch_node(state):
    """7. DISPATCH: give the next pending task to its specialist, one at a time. No LLM call.

    Sequential collaboration: agent 1 finishes, then agent 2 starts and sees agent 1's answer.
    No task left, or MAX_AGENT_RUNS reached -> active_agent None -> final_response.
    """
    if not supervisor.can_start_next_task(state):
        return {"active_agent": None, "active_task": None}
    pending = list(state["pending_tasks"])
    task = pending.pop(0)
    description = task["task"]
    if task["requested_by"] != "supervisor":
        description += f" (handed over by the {SPECIALISTS[task['requested_by']].title})"
    trace(f"Supervisor -> {SPECIALISTS[task['agent']].title}: {description}")
    return {"active_agent": task["agent"], "active_task": description, "pending_tasks": pending,
            "agent_runs": state.get("agent_runs", 0) + 1, "iteration_count": 0}


def specialist_node(state, runtime, specialist, model_with_tools):
    """8. SPECIALIST AGENT (the "reason" step of ReAct): the same function runs all three agents.

    Receives: the state, the runtime context, the Specialist and ITS tool-bound model.
    Sends:    system prompt (build_instructions, 3) + the whole conversation to the LLM.
    Returns:  either the LLM's tool calls (-> tools node) or its final answer (-> task finished).
    """
    iteration = state.get("iteration_count", 0) + 1
    prompt = AGENT_TEMPLATE.invoke({"instructions": build_instructions(state, specialist),
                                    "messages": state["messages"]})

    # 8a. LLM CALL: the model only knows THIS agent's tools (bind_tools, specialists.py 6)
    try:
        response = model_with_tools.invoke(prompt)
    except Exception as error:
        # 8b. Graceful fallback: earlier agents already answered -> keep their work, report this part
        if state.get("completed_tasks"):
            print(f"  [agent] {specialist.title} failed: {error!r}")
            text = f"Sorry, part of your request could not be handled right now. {llm_error_message(error)}"
            return {"iteration_count": iteration, **finish_task(state, text)}
        return {"iteration_count": iteration, "error": error_info(error)}

    # 8c. The LLM requested tools -> keep its message; the tools node runs them next
    if response.tool_calls:
        if iteration < MAX_ITERATIONS:
            trace(f"{specialist.title}, iteration {iteration}: {len(response.tool_calls)} tool call(s)")
            return {"messages": [response], "iteration_count": iteration}
        # 8d. Step limit reached while the LLM still wanted tools: answer the open tool calls
        #     (so the saved history stays valid for Gemini) and end this agent's task.
        trace(f"{specialist.title} stopped: reached the limit of {MAX_ITERATIONS} iterations")
        closing = [
            ToolMessage(content=json.dumps({"success": False, "error": "Not executed: step limit reached."}),
                        name=call["name"], tool_call_id=call["id"])
            for call in response.tool_calls
        ]
        return {"messages": [response, *closing], "iteration_count": iteration, **finish_task(state, LIMIT_REPLY)}

    # 8e. The LLM answered in text. An empty answer is replaced by a polite fallback.
    text = response.text.strip() or FALLBACK_REPLY

    # 8f. Safety net (Operations Agent only): the LLM asked "Do you want me to cancel it?" in its
    #     own words instead of calling cancel_order. Create a FORMAL approval for the order being
    #     discussed (same checks as the tools node). Ineligible or unknown orders keep the text.
    order_id = state.get("current_order_id")
    if specialist.name == "operations" and order_id and approval.asks_for_cancellation_confirmation(text):
        _result, pending = approval.request_cancellation_approval({"order_id": order_id}, runtime.context)
        if pending is not None:
            trace(f"The LLM asked for confirmation itself: formal approval created for order #{order_id}")
            return {"iteration_count": iteration, "pending_approval": pending}

    # 8g. The agent's answer becomes its report; dispatch decides what happens next
    return {"iteration_count": iteration, **finish_task(state, text)}


def tools_node(state, runtime: Runtime[ToolContext]):
    """9. TOOLS (the "act + observe" steps of ReAct), shared by all specialists. No LLM call.

    The LLM supplied only tool NAMES and ARGUMENTS. The backend decides everything else:
    the user comes from runtime.context, and permissions use state["active_agent"] (set by dispatch).
    Returns: one ToolMessage per call (sent back to the LLM next) + updated tracking fields.
    """
    ctx = runtime.context
    agent_name = state.get("active_agent")
    title = SPECIALISTS[agent_name].title if agent_name in SPECIALISTS else "This agent"
    tool_results = list(state.get("tool_results", []))
    pending_tasks = list(state.get("pending_tasks", []))
    handoff_count = state.get("handoff_count", 0)
    current_order_id, current_lead_id = state.get("current_order_id"), state.get("current_lead_id")
    messages, pending = [], None

    for call in state["messages"][-1].tool_calls:
        name, args = call["name"], dict(call.get("args") or {})
        trace(f"Action ({title}): {name}({args})")

        # 9a. Handoff (a control tool): the supervisor's rules decide whether another agent joins
        if name == HANDOFF_TOOL and is_tool_allowed(agent_name, name):
            result, task = supervisor.request_handoff(agent_name, args, state, pending_tasks, handoff_count)
            if task is not None:
                pending_tasks.append(task)
                handoff_count += 1
            messages.append(ToolMessage(content=json.dumps(result), name=name, tool_call_id=call["id"]))
            trace(f"Observation: {result}")
            continue

        # 9b. BACKEND permission check: a real tool, but not one of the ACTIVE agent's tools
        if name in TOOL_REGISTRY and not is_tool_allowed(agent_name, name):
            result = error_result("not_permitted", f"{title} is not allowed to use {name}. "
                                                   f"Use {HANDOFF_TOOL} if another agent is needed.")
        # 9c. Approval-gated tools are NEVER executed here: they only prepare an approval (HITL step 1)
        elif name in APPROVAL_REQUIRED_TOOLS:
            if pending is not None:
                result = error_result("invalid_input", "Only one order can be cancelled at a time.")
            else:
                try:
                    result, pending = approval.request_cancellation_approval(args, ctx)
                except Exception as error:  # e.g. the database is down
                    ctx.db.rollback()
                    print(f"  [tools] cancel_order check failed: {error!r}")
                    result = error_result("tool_error", "The cancellation check is temporarily unavailable.")
        # 9d. The same call already succeeded in this turn -> reuse it (no duplicate ticket or lead)
        elif (previous := find_duplicate(tool_results, name, args)) is not None:
            result = {**previous, "duplicate": True, "note": "Already done in this request; this is the earlier result."}
        # 9e. Every other tool: validate and run the real Python function (tools.py 16)
        else:
            result = execute_tool(name, args, ctx)

        # 9f. Observe: remember the result and the order / lead being discussed
        if result.get("success") and result.get("order_id"):
            current_order_id = result["order_id"]
        if result.get("success") and result.get("lead_id"):
            current_lead_id = result["lead_id"]
        tool_results.append({"agent": agent_name, "tool": name, "args": args, "result": result})
        messages.append(ToolMessage(content=json.dumps(result, default=str), name=name, tool_call_id=call["id"]))
        trace(f"Observation: {describe_result(name, result)}")

    # 9g. The tool results go into the conversation, so the agent's LLM reads them next
    update = {"messages": messages, "tool_results": tool_results, "current_order_id": current_order_id,
              "current_lead_id": current_lead_id, "pending_tasks": pending_tasks, "handoff_count": handoff_count}
    if pending is not None:
        update["pending_approval"] = pending
    return update


def final_response_node(state, llm):
    """10. FINAL RESPONSE (supervisor): one reply for the customer, added to the conversation.

    - No specialist worked (small talk, unrelated, invalid routing): LLM CALL (direct_reply).
    - One specialist: its answer IS the reply (no extra LLM call).
    - Several: LLM CALL to combine them (consolidate).
    """
    # 10a. Write the reply from the specialists' reports, or let the supervisor answer itself
    reports = state.get("completed_tasks", [])
    if reports:
        text = supervisor.consolidate(llm, state.get("query") or "", reports)
    else:
        try:
            text = supervisor.direct_reply(llm, state["messages"])
        except Exception as error:
            return {"error": error_info(error)}
    text = text or FALLBACK_REPLY

    # 10b. Tasks left over because a limit was reached: say so instead of ignoring them
    if state.get("pending_tasks"):
        trace(f"Unfinished tasks (limit reached): {state['pending_tasks']}")
        text += "\n\n" + supervisor.UNFINISHED_NOTE
    return {"messages": [AIMessage(content=text)], "reply": text, "pending_tasks": []}


def ask_approval_node(state):
    """11. ASK APPROVAL (HITL): add the backend's fixed yes/no question to the conversation.

    Answers that other agents already gave in this turn are shown first, so nothing is lost.
    """
    question = approval.approval_question(PendingApproval.model_validate(state["pending_approval"]))
    earlier = [task["report"] for task in state.get("completed_tasks", []) if task.get("report")]
    text = "\n\n".join([*earlier, question])
    return {"messages": [AIMessage(content=text)], "reply": text}


def human_approval_node(state, runtime: Runtime[ToolContext]):
    """12. HUMAN APPROVAL (HITL step 2): pause with interrupt(), then act on the customer's answer.

    The first run stops at interrupt(): the checkpointer saves the paused graph and the API
    returns the question. The next customer message resumes it (run_turn, 16d): interrupt()
    then RETURNS that message and this node runs again from the top. No LLM is called here.
    """
    # 12a. Pause here until the customer answers
    pending = PendingApproval.model_validate(state["pending_approval"])
    answer = interrupt({"type": "cancel_order_approval", "order_id": pending.order_id,
                        "question": approval.approval_question(pending)})
    reply = str(answer).strip()
    ctx = runtime.context

    # 12b. The approval is bound to the user and session that asked: anyone else is refused,
    #      and the graph keeps waiting for the real owner.
    if not approval.approval_matches(pending.model_dump(), pending.order_id, ctx):
        return Command(goto="human_approval",
                       update={"reply": "There is no pending approval for you in this conversation."})

    normalized = reply.lower().rstrip(".!")
    # 12c. "yes": run the gated action (it re-checks everything itself, approval.py 6)
    if normalized in approval.APPROVE_REPLIES:
        result = approval.execute_approved_cancellation(pending.model_dump(), pending.order_id, ctx)
        trace(f"Approved action: cancel_order({pending.order_id!r}) -> {result}")
        if result["success"]:
            text = approval.cancellation_message(result)
        else:
            text = f"Sorry, order #{pending.order_id} could not be cancelled: {result['error']}"
        tool_results = [{"agent": "operations", "tool": "cancel_order",
                         "args": {"order_id": pending.order_id}, "result": result}]
    # 12d. "no": leave the order unchanged
    elif normalized in approval.REJECT_REPLIES:
        text = f"Okay, I have not cancelled order #{pending.order_id}. It remains unchanged."
        tool_results = []
    # 12e. Anything else: withdraw the approval and let the supervisor route it as a new request
    else:
        trace("Reply was not yes/no: approval withdrawn, treating it as a new request")
        return Command(goto="supervisor", update={"pending_approval": None, "messages": [HumanMessage(content=reply)]})

    # 12f. The Operations Agent's task is finished with this outcome. The approval is cleared
    #      (one approval = one use) and dispatch continues with any remaining tasks.
    report = {"agent": pending.requested_by, "task": f"Cancel order #{pending.order_id}", "report": text}
    return Command(goto="dispatch", update={
        "pending_approval": None, "tool_results": tool_results, "error": None, "active_agent": None,
        "completed_tasks": [report], "turn_start": len(state["messages"]),
        "messages": [HumanMessage(content=reply)],
    })


def handle_error_node(state):
    """13. HANDLE ERROR: the LLM failed. Remove this turn from memory and keep a readable reply.

    Removing the turn's messages keeps the saved history valid (no half-finished tool calls).
    """
    turn = state["messages"][state.get("turn_start", len(state["messages"]) - 1):]
    trace(f"Error: {state['error']['message']}")
    return {"messages": [RemoveMessage(id=m.id) for m in turn], "reply": state["error"]["message"]}


# ---------------------------------------------------------------------------
# Conditional edges: small functions that pick the next node from the state
# ---------------------------------------------------------------------------


def route_after_supervisor(state):
    """14a. supervisor -> dispatch, or handle_error if the routing call failed."""
    return "handle_error" if state.get("error") else "dispatch"


def route_after_dispatch(state):
    """14b. dispatch -> the active specialist's node, or final_response when no task is left.

    Only names from SPECIALISTS are possible, so an invalid agent can never be routed to.
    """
    agent_name = state.get("active_agent")
    return SPECIALISTS[agent_name].node if agent_name in SPECIALISTS else "final_response"


def route_after_agent(state):
    """14c. The ReAct decision: tool calls -> tools (loop); finished -> dispatch (next task)."""
    if state.get("error"):
        return "handle_error"
    if state.get("pending_approval"):
        return "ask_approval"   # 8f: informal confirmation turned into a formal approval
    if state.get("active_agent"):
        return "tools"          # the agent is still working: it requested tools
    return "dispatch"


def route_after_tools(state):
    """14d. A cancellation is waiting for approval -> ask the customer; otherwise back to the SAME agent."""
    if state.get("pending_approval"):
        return "ask_approval"
    return SPECIALISTS[state["active_agent"]].node


def route_after_final(state):
    """14e. final_response -> END, or handle_error if the supervisor's direct reply failed."""
    return "handle_error" if state.get("error") else END


# ---------------------------------------------------------------------------
# Building the graph
# ---------------------------------------------------------------------------


def build_graph(llm, checkpointer=None):
    """15. Wire the supervisor, the specialists and the shared nodes together and compile.

    Receives: ONE LangChain chat model (llm.py 2, or a fake one in the tests) and the checkpointer.
    Returns:  the compiled graph (built once at startup, then used for every request).
    """
    # 15a. One tool binding per specialist, all from the same model (specialists.py 6)
    models = bind_specialist_models(llm)
    agent_nodes = [specialist.node for specialist in SPECIALISTS.values()]

    def make_specialist(specialist):
        def run(state: SupportState, runtime: Runtime[ToolContext]):
            return specialist_node(state, runtime, specialist, models[specialist.name])
        return run

    def run_supervisor(state: SupportState):
        return supervisor_node(state, llm)

    def run_final_response(state: SupportState):
        return final_response_node(state, llm)

    builder = StateGraph(SupportState, context_schema=ToolContext)

    # 15b. Nodes
    builder.add_node("supervisor", run_supervisor)
    builder.add_node("dispatch", dispatch_node)
    for specialist in SPECIALISTS.values():
        builder.add_node(specialist.node, make_specialist(specialist))
    builder.add_node("tools", tools_node)
    builder.add_node("final_response", run_final_response)
    builder.add_node("ask_approval", ask_approval_node)
    builder.add_node("human_approval", human_approval_node, destinations=("human_approval", "supervisor", "dispatch"))
    builder.add_node("handle_error", handle_error_node)

    # 15c. Edges and conditional edges
    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", route_after_supervisor, ["dispatch", "handle_error"])
    builder.add_conditional_edges("dispatch", route_after_dispatch, [*agent_nodes, "final_response"])
    for node in agent_nodes:
        builder.add_conditional_edges(node, route_after_agent, ["tools", "dispatch", "ask_approval", "handle_error"])
    builder.add_conditional_edges("tools", route_after_tools, [*agent_nodes, "ask_approval"])
    builder.add_conditional_edges("final_response", route_after_final, [END, "handle_error"])
    builder.add_edge("ask_approval", "human_approval")
    builder.add_edge("handle_error", END)

    # 15d. Compile with the checkpointer, so the state is saved after every node
    return builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Running one customer turn (used by POST /chat and by the CLI)
# ---------------------------------------------------------------------------


@dataclass
class TurnResult:
    """16. What one customer message produced (the API turns it into a ChatResponse)."""

    reply: str
    tools_used: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    agents_used: list[str] = field(default_factory=list)  # e.g. ["operations", "knowledge"]
    pending_order_id: str | None = None
    failed: bool = False              # True when the LLM call failed (reply = readable error)
    error_status: int | None = None   # the LLM error's status code (429, 503...), if it had one

    @property
    def awaiting_approval(self):
        return self.pending_order_id is not None


def knowledge_sources(tool_results):
    """16a. The knowledge base sources retrieved in this turn, without duplicates."""
    sources = []
    for record in tool_results:
        if record["tool"] == "search_knowledge_base" and record["result"].get("found"):
            for hit in record["result"]["results"]:
                if hit["source"] not in sources:
                    sources.append(hit["source"])
    return sources


def agents_used(state):
    """16b. The specialists that worked in this turn, in order (incl. one waiting for approval)."""
    names = [task["agent"] for task in state.get("completed_tasks", [])]
    if state.get("pending_approval") and state.get("active_agent") and state["active_agent"] not in names:
        names.append(state["active_agent"])
    return list(dict.fromkeys(names))


def run_turn(graph, thread_id, message, ctx):
    """16c. Handle one customer message in the conversation (thread) thread_id.

    Receives: the compiled graph, the thread ID, the message and the trusted ToolContext.
    Returns:  a TurnResult.
    """
    # 16d. Paused at an approval -> RESUME with the message; otherwise START a new turn
    config = memory.thread_config(thread_id, RECURSION_LIMIT)
    if graph.get_state(config).interrupts:
        graph_input = Command(resume=message)
    else:
        graph_input = {"messages": [HumanMessage(content=message)]}

    # 16e. Run the graph. The checkpointer loads this thread's saved state first and saves after every node.
    try:
        state = graph.invoke(graph_input, config, context=ctx)
    except GraphRecursionError:  # safety net; the agent and handoff limits normally stop first
        return TurnResult(reply=LIMIT_REPLY, failed=True)

    # 16f. Summarise the final state for the API / CLI
    pending = state.get("pending_approval")
    error = state.get("error")
    results = state.get("tool_results", [])
    return TurnResult(
        reply=state.get("reply") or FALLBACK_REPLY,
        tools_used=[record["tool"] for record in results],
        sources=knowledge_sources(results),
        agents_used=agents_used(state),
        pending_order_id=pending["order_id"] if pending else None,
        error_status=error["status"] if error else None,
        failed=error is not None,
    )
