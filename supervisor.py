"""SupportDesk AI - The supervisor: routing, handoff rules, limits and the final reply.

The supervisor has NO business tools and never touches business data. It
1. classifies AND routes the customer's message in ONE structured LLM call (2),
2. turns that decision into a task list and enforces the multi-agent limits (3-5),
3. answers by itself when no specialist is needed (6, LLM call),
4. combines several specialist answers into one reply (8, LLM call only if there are several).
These are plain functions; the graph nodes that call them are in agent.py (6, 7, 10).
"""

from langchain_core.output_parsers import StrOutputParser
from pydantic import ValidationError

from llm import AGENT_TEMPLATE, CONSOLIDATION_TEMPLATE, SUPERVISOR_TEMPLATE, validate_classification
from prompts import SUPERVISOR_REPLY_PROMPT
from schemas import RoutingDecision
from specialists import SPECIALISTS, HandoffArgs
from tools import error_result

# 1. Multi-agent safety limits, per customer message
MAX_AGENT_RUNS = 3   # specialist runs (supervisor tasks + handoffs together)
MAX_HANDOFFS = 2     # handoffs requested by specialists
UNFINISHED_NOTE = "I could not handle every part of your request at once. Please ask about the rest separately."


def route_request(llm, query):
    """2. LLM CALL - ROUTING: one structured call returns the classification AND the routing plan.

    Receives: the chat model and the text to classify (llm.classification_input).
    Sends:    SUPERVISOR_PROMPT + the text; Gemini must answer with the RoutingDecision schema.
    Returns:  a validated RoutingDecision. Raises ValueError (incl. Pydantic's ValidationError)
              if it is empty or invalid, e.g. an unknown agent; the supervisor then answers itself.
    """
    chain = SUPERVISOR_TEMPLATE | llm.with_structured_output(RoutingDecision)
    result = chain.invoke({"query": query})
    if result is None:
        raise ValueError("Gemini returned an empty routing decision.")
    return validate_classification(result, RoutingDecision)


def new_task(agent, task, requested_by):
    """3. A task for one specialist: who should do it, what, and who asked (supervisor or an agent)."""
    return {"agent": agent, "task": task, "requested_by": requested_by}


def plan_tasks(decision, message):
    """3a. BACKEND: turn the LLM's routing decision into the task list of this turn.

    - At most ONE task per agent (no repeated routing to the same agent), so at most three.
    - No tasks but a specialist category -> that specialist gets the whole message.
    - Category "other" with no tasks -> an empty plan: the supervisor answers itself.
    """
    tasks = []
    for routed in decision.tasks:
        if all(task["agent"] != routed.agent for task in tasks):
            tasks.append(new_task(routed.agent, routed.task, "supervisor"))
    if not tasks and decision.category in SPECIALISTS:
        tasks.append(new_task(decision.category, message, "supervisor"))
    return tasks


def describe_plan(tasks):
    """3b. Short text for the trace, e.g. "Operations Agent -> Knowledge Agent"."""
    return " -> ".join(SPECIALISTS[task["agent"]].title for task in tasks) or "supervisor answers directly"


def can_start_next_task(state):
    """4. Is there a next task, and is another specialist run still allowed in this turn?"""
    return bool(state.get("pending_tasks")) and state.get("agent_runs", 0) < MAX_AGENT_RUNS


def request_handoff(from_agent, args, state, pending_tasks, handoff_count):
    """5. BACKEND: a specialist called handoff_to_agent. Decide whether another agent may join.

    Returns (tool_result, new_task or None). Refused, so that agents can never loop:
    - an invalid agent name or task,
    - a handoff to itself, or to an agent that already has a task in this turn,
    - more than MAX_HANDOFFS handoffs, or more than MAX_AGENT_RUNS specialist runs.
    """
    # 5a. Validate the arguments the LLM wrote
    try:
        handoff = HandoffArgs.model_validate(args)
    except ValidationError:
        return error_result("invalid_input", "handoff_to_agent needs an agent (knowledge, operations or sales) "
                                             "and a short task."), None

    # 5b. Refuse self-handoffs, repeated agents and handoffs beyond the limits
    target = SPECIALISTS[handoff.agent]
    involved = {from_agent} | {task["agent"] for task in state.get("completed_tasks", []) + pending_tasks}
    if handoff.agent == from_agent:
        return error_result("handoff_refused", "You cannot hand off to yourself. Answer this part yourself."), None
    if handoff.agent in involved:
        return error_result("handoff_refused", f"The {target.title} already handles part of this request."), None
    runs_planned = state.get("agent_runs", 0) + len(pending_tasks)
    if handoff_count >= MAX_HANDOFFS or runs_planned >= MAX_AGENT_RUNS:
        return error_result("handoff_refused", "Handoff limit reached. Answer what you can and tell the "
                                               "customer which part could not be handled."), None

    # 5c. Accepted: the new task is queued; dispatch starts it after the current agent finishes
    result = {"success": True, "handoff_to": handoff.agent,
              "message": f"The {target.title} will handle: {handoff.task}. Now answer only your own part."}
    return result, new_task(handoff.agent, handoff.task, from_agent)


def direct_reply(llm, messages):
    """6. LLM CALL: the supervisor answers by itself (no specialist needed, or routing failed). No tools.

    Sends SUPERVISOR_REPLY_PROMPT + the conversation. Raises the LLM error, if any;
    returns "" for an empty answer (the caller uses a fallback).
    """
    prompt = AGENT_TEMPLATE.invoke({"instructions": SUPERVISOR_REPLY_PROMPT, "messages": messages})
    return llm.invoke(prompt).text.strip()


def source_lines(text):
    """7. The "Source: ..." parts of an answer (the RAG citations)."""
    return [line[line.index("Source:"):].strip() for line in text.splitlines() if "Source:" in line]


def consolidate(llm, query, reports):
    """8. FINAL RESPONSE: one reply from the specialists' answers ("reports").

    - One answer -> used as it is (NO extra LLM call).
    - Several -> LLM CALL with CONSOLIDATION_PROMPT. If that fails or comes back empty,
      the answers are simply joined, so a finished task is never lost.
    """
    answers = [report["report"] for report in reports if report.get("report")]
    if len(answers) <= 1:
        return answers[0] if answers else ""

    listing = "\n".join(f"- {SPECIALISTS[r['agent']].title}: {r['report']}" for r in reports if r.get("report"))
    try:
        combined = (CONSOLIDATION_TEMPLATE | llm | StrOutputParser()).invoke(
            {"query": query, "answers": listing}).strip()
    except Exception as error:  # the specialists' work is done; do not fail the whole turn
        print(f"  [supervisor] Consolidation failed, joining the answers instead: {error!r}")
        combined = ""
    if not combined:
        return "\n\n".join(answers)

    # 8a. Keep every Knowledge Agent citation, even if the LLM dropped it
    missing = [line for answer in answers for line in source_lines(answer) if line not in combined]
    return combined + ("\n" + "\n".join(dict.fromkeys(missing)) if missing else "")
