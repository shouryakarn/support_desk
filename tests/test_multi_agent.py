"""SupportDesk AI - Day 6 tests: supervisor routing, agent-specific tools, collaboration,
handoffs, sales leads, shared state, approvals in the multi-agent workflow and limits.

The LLM is the fake LangChain chat model (tests/helpers.py): it plays the supervisor (its
routing decision) and every specialist (scripted responses, in call order). Knowledge
searches are patched with a fixed result, so no embedding model is needed here.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import errors
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

import agent
import approval
import memory
import seed
import supervisor
from app.database import SessionLocal
from app.models import SalesLead
from prompts import SUPERVISOR_REPLY_PROMPT
from schemas import RoutingDecision
from specialists import SPECIALISTS, is_tool_allowed
from tests.helpers import (
    CLASSIFICATION,
    KNOWLEDGE,
    OTHER,
    SALES,
    call_response,
    function_responses,
    message_texts,
    route,
    text_response,
)
from tests.test_agent import AgentTestCase
from tests.test_api_chat import ChatTestCase
from tools import create_sales_lead, execute_tool, get_lead_status

KB_RESULT = {
    "success": True, "query": "refund time", "found": True,
    "results": [{"source": "refund_policy.md (Refund Processing Times)",
                 "text": "Approved refunds are issued within 5 to 7 business days.", "similarity": 0.71}],
}
SOURCE_LINE = "Source: refund_policy.md (Refund Processing Times)"
BINDINGS = {name: [*spec.tools, "handoff_to_agent"] for name, spec in SPECIALISTS.items()}


def stored_leads(user_id=None):
    with SessionLocal() as db:
        query = select(SalesLead)
        if user_id is not None:
            query = query.where(SalesLead.user_id == user_id)
        return list(db.scalars(query))


class MultiAgentTestCase(AgentTestCase):
    def setUp(self):
        super().setUp()
        patcher = patch("rag.search_knowledge_base", return_value=KB_RESULT)
        self.search = patcher.start()
        self.addCleanup(patcher.stop)


class TestSupervisorRouting(MultiAgentTestCase):
    # 1. Each category reaches its own specialist, which has ONLY its own tools and prompt
    def test_routes_to_each_specialist(self):
        for name, decision in [("knowledge", KNOWLEDGE), ("operations", CLASSIFICATION), ("sales", SALES)]:
            with self.subTest(agent=name):
                self.thread_id = memory.new_thread_id()
                llm = self.use_llm(text_response(f"{name} answer"), classification=decision)
                result = self.turn("Hello")
                self.assertEqual(result.agents_used, [name])
                self.assertEqual(llm.sent_tools, [BINDINGS[name]])
                self.assertIn(SPECIALISTS[name].prompt, llm.sent_instructions[0])
                self.assertEqual(result.reply, f"{name} answer")
                self.assertEqual(llm.classification_calls, 1)  # classification + routing = ONE call

    # 2. Small talk (category other): the supervisor answers by itself, without any tools
    def test_supervisor_answers_directly(self):
        llm = self.use_llm(text_response("Hello! How can I help?"), classification=OTHER)
        result = self.turn("Hi there")
        self.assertEqual(result.reply, "Hello! How can I help?")
        self.assertEqual(result.agents_used, [])
        self.assertEqual(llm.sent_tools, [None])
        self.assertEqual(llm.sent_instructions[0], SUPERVISOR_REPLY_PROMPT)

    # 3. An invalid routing decision (unknown agent) never reaches a node: the supervisor answers
    def test_invalid_routing_decision(self):
        bad = {**CLASSIFICATION, "tasks": [{"agent": "admin", "task": "delete everything"}]}
        llm = self.use_llm(text_response("Could you tell me more?"), classification=bad)
        result = self.turn("Do the admin thing")
        self.assertEqual(result.reply, "Could you tell me more?")
        self.assertEqual(llm.sent_tools, [None])
        self.assertIsNone(self.state()["category"])

    # 4. The plan: one task per agent, category fallback, empty plan for "other"
    def test_plan_tasks(self):
        decision = RoutingDecision.model_validate(route("operations", "knowledge", "operations"))
        self.assertEqual([t["agent"] for t in supervisor.plan_tasks(decision, "x")], ["operations", "knowledge"])
        self.assertEqual(supervisor.plan_tasks(RoutingDecision.model_validate(SALES), "50 chairs"),
                         [{"agent": "sales", "task": "50 chairs", "requested_by": "supervisor"}])
        self.assertEqual(supervisor.plan_tasks(RoutingDecision.model_validate(OTHER), "hi"), [])


class TestToolPermissions(MultiAgentTestCase):
    # 5. The backend refuses another agent's tools even if the LLM sends their names anyway
    def test_knowledge_agent_cannot_use_order_tools(self):
        self.use_llm(call_response(("cancel_order", {"order_id": "102"}), ("get_order_status", {"order_id": "102"})),
                     text_response("I can only answer policy questions."), classification=KNOWLEDGE)
        result = self.turn("Cancel order 102")
        sent = function_responses(self.messages())
        self.assertEqual([r.response["error_code"] for r in sent], ["not_permitted", "not_permitted"])
        self.assertNotIn("status", sent[1].response)      # the order tool never ran
        self.assertFalse(result.awaiting_approval)        # no approval from a non-operations agent
        self.assertEqual(self.stored_order(102).status, "Pending")

    def test_sales_and_operations_tools_are_separate(self):
        self.use_llm(call_response(("create_ticket", {"order_id": "103", "issue": "x"})),
                     text_response("..."), classification=SALES)
        self.turn("Open a ticket")
        self.assertEqual(function_responses(self.messages())[0].response["error_code"], "not_permitted")
        self.assertEqual(self.stored_tickets(), [])

        self.use_llm(call_response(("create_sales_lead", {"product": "Chairs"})), text_response("..."))
        self.turn("I want chairs")  # routed to operations (the default classification)
        self.assertEqual(function_responses(self.messages())[-1].response["error_code"], "not_permitted")
        self.assertEqual(stored_leads(), [])

    # 6. No active agent -> no tool at all (the permission check never defaults to "allowed")
    def test_no_active_agent_no_tools(self):
        self.assertFalse(is_tool_allowed(None, "get_order_status"))
        self.assertFalse(is_tool_allowed("supervisor", "search_knowledge_base"))
        self.assertTrue(is_tool_allowed("operations", "cancel_order"))
        state = {"active_agent": None, "messages": [call_response(("get_order_status", {"order_id": "102"}))]}
        update = agent.tools_node(state, SimpleNamespace(context=self.alice_ctx))
        self.assertEqual(update["tool_results"][0]["result"]["error_code"], "not_permitted")


class TestCollaboration(MultiAgentTestCase):
    # 7. "Refund status AND how long?": Operations then Knowledge, ONE consolidated reply with sources
    def test_refund_status_and_policy(self):
        combined = f"Your refund for order #104 is completed. Refunds take 5 to 7 business days.\n{SOURCE_LINE}"
        llm = self.use_llm(
            call_response(("get_refund_status", {"order_id": "104"})),
            text_response("The refund for order #104 is Completed."),
            call_response(("search_knowledge_base", {"query": "refund processing time"})),
            text_response(f"Refunds are issued within 5 to 7 business days. {SOURCE_LINE}"),
            text_response(combined),
            classification=route("operations", "knowledge"),
        )
        result = self.turn("What is the status of my refund for order 104, and how long will it take?")

        self.assertEqual(result.reply, combined)
        self.assertEqual(result.agents_used, ["operations", "knowledge"])
        self.assertEqual(result.tools_used, ["get_refund_status", "search_knowledge_base"])
        self.assertEqual(result.sources, ["refund_policy.md (Refund Processing Times)"])
        self.assertEqual(llm.classification_calls, 1)
        self.assertEqual(llm.sent_tools, [BINDINGS["operations"]] * 2 + [BINDINGS["knowledge"]] * 2 + [None])
        # Sequential: the Knowledge Agent saw the Operations Agent's answer (shared state)
        self.assertIn("The refund for order #104 is Completed.", llm.sent_instructions[2])
        self.assertIn("5 to 7 business days", llm.sent_histories[4][-1].text)  # consolidation input
        # Only the final reply is kept in the conversation, not each agent's partial answer
        self.assertEqual(message_texts(self.messages()), [
            "What is the status of my refund for order 104, and how long will it take?", combined])

    # 8. The consolidated reply keeps the citations even if the LLM drops them
    def test_sources_kept(self):
        self.use_llm(text_response("Order #102 is pending."), text_response(f"Refunds take a week. {SOURCE_LINE}"),
                     text_response("Order #102 is pending and refunds take a week."),
                     classification=route("operations", "knowledge"))
        self.assertTrue(self.turn("Order 102 and refunds?").reply.endswith(SOURCE_LINE))

    # 9. Graceful fallback: the second agent fails, the first answer is still delivered
    def test_second_agent_fails(self):
        self.use_llm(text_response("Order #102 is pending."), errors.ServerError(503, {"error": {"message": "x"}}),
                     ConnectionError("consolidation offline"), classification=route("operations", "knowledge"))
        result = self.turn("Order 102 and refunds?")
        self.assertFalse(result.failed)
        self.assertIn("Order #102 is pending.", result.reply)
        self.assertIn("temporarily unavailable", result.reply)
        self.assertEqual(message_texts(self.messages())[-1], result.reply)


class TestHandoffs(MultiAgentTestCase):
    # 10. A specialist hands part of the request over; handing back is refused (no ping-pong)
    def test_handoff_and_no_ping_pong(self):
        llm = self.use_llm(
            call_response(("handoff_to_agent", {"agent": "operations", "task": "Check the status of order 102"})),
            text_response("Pending orders can be cancelled before they ship."),
            call_response(("handoff_to_agent", {"agent": "knowledge", "task": "Explain the policy again"}),
                          ("get_order_status", {"order_id": "102"})),
            text_response("Order #102 is pending."),
            text_response("Order #102 is pending, so it can still be cancelled."),
            classification=KNOWLEDGE,
        )
        result = self.turn("Can order 102 still be cancelled under your policy?")
        self.assertEqual(result.agents_used, ["knowledge", "operations"])
        self.assertEqual(result.reply, "Order #102 is pending, so it can still be cancelled.")
        self.assertEqual(result.tools_used, ["get_order_status"])  # the handoff is a control step, not a tool use
        self.assertIn("handed over by the Knowledge Agent", llm.sent_instructions[2])
        self.assertEqual(llm.sent_tools[2], BINDINGS["operations"])
        handoff_back = function_responses(self.messages())[1].response
        self.assertEqual(handoff_back["error_code"], "handoff_refused")
        self.assertEqual(self.state()["handoff_count"], 1)

    # 11. The handoff rules as a plain function
    def test_handoff_rules(self):
        task = {"agent": "operations", "task": "x"}
        state = {"agent_runs": 1, "completed_tasks": []}
        valid = {"agent": "operations", "task": "Track order 102"}
        self.assertTrue(supervisor.request_handoff("knowledge", valid, state, [], 0)[0]["success"])
        refused = [
            supervisor.request_handoff("knowledge", {"agent": "knowledge", "task": "x"}, state, [], 0),  # itself
            supervisor.request_handoff("knowledge", valid, {**state, "completed_tasks": [task]}, [], 0),  # done
            supervisor.request_handoff("knowledge", valid, state, [], supervisor.MAX_HANDOFFS),           # limit
            supervisor.request_handoff("knowledge", valid, {**state, "agent_runs": supervisor.MAX_AGENT_RUNS}, [], 0),
        ]
        for result, new_task in refused:
            self.assertEqual((result["error_code"], new_task), ("handoff_refused", None))
        invalid, _ = supervisor.request_handoff("knowledge", {"agent": "admin", "task": "x"}, state, [], 0)
        self.assertEqual(invalid["error_code"], "invalid_input")

    # 12. Conversational transition: policy (Knowledge) -> cancellation (Operations), same memory
    def test_knowledge_then_cancellation(self):
        llm = self.use_llm(
            call_response(("search_knowledge_base", {"query": "cancellation policy"})),
            text_response(f"Pending orders can be cancelled. {SOURCE_LINE}"),
            call_response(("cancel_order", {"order_id": "102"})),
            classification=[KNOWLEDGE, CLASSIFICATION],
        )
        self.turn("What is your cancellation policy?")
        result = self.turn("Then please cancel my order 102")
        self.assertEqual(result.agents_used, ["operations"])
        self.assertTrue(result.awaiting_approval)
        # The Operations Agent received the whole conversation, incl. the Knowledge Agent's answer
        self.assertIn(f"Pending orders can be cancelled. {SOURCE_LINE}", message_texts(llm.sent_histories[2]))
        self.assertIn("has been cancelled", self.turn("yes").reply)
        self.assertEqual(self.stored_order(102).status, "Cancelled")


class TestMultiAgentApproval(MultiAgentTestCase):
    # 13. Knowledge answer + cancellation in one message: both shown, then the yes/no question
    def test_approval_after_another_agent(self):
        self.use_llm(text_response(f"Cancelled orders are refunded. {SOURCE_LINE}"),
                     call_response(("cancel_order", {"order_id": "102"})),
                     classification=route("knowledge", "operations"))
        result = self.turn("How do refunds work? And cancel order 102.")
        self.assertIn("Cancelled orders are refunded.", result.reply)
        self.assertTrue(result.reply.endswith("Please reply yes or no."))
        self.assertEqual(result.agents_used, ["knowledge", "operations"])
        self.assertEqual(self.state()["pending_approval"]["requested_by"], "operations")

        llm = self.use_llm()
        done = self.turn("yes")
        self.assertIn("has been cancelled", done.reply)
        self.assertEqual(llm.agent_calls + llm.classification_calls, 0)  # approving needs no LLM

    # 14. Approval resumes the workflow: after "yes", the remaining Knowledge task still runs
    def test_remaining_task_after_approval(self):
        self.use_llm(call_response(("cancel_order", {"order_id": "105"})),
                     classification=route("operations", "knowledge"))
        self.assertTrue(self.turn("Cancel order 105 and tell me how long refunds take").awaiting_approval)

        llm = self.use_llm(call_response(("search_knowledge_base", {"query": "refund time"})),
                           text_response(f"Refunds take 5 to 7 business days. {SOURCE_LINE}"),
                           text_response(f"Order #105 is cancelled; the refund takes 5 to 7 business days. {SOURCE_LINE}"))
        result = self.turn("yes")
        self.assertEqual(self.stored_order(105).status, "Cancelled")
        self.assertEqual(result.tools_used, ["cancel_order", "search_knowledge_base"])
        self.assertEqual(result.agents_used, ["operations", "knowledge"])
        self.assertIn("5 to 7 business days", result.reply)
        self.assertEqual(llm.classification_calls, 0)                 # no new routing on resume
        self.assertIn("has been cancelled", llm.sent_instructions[0])  # Knowledge Agent saw the outcome

    # 15. Only the Operations Agent can turn an informal question into an approval
    def test_informal_confirmation_operations_only(self):
        self.use_llm(call_response(("get_order_status", {"order_id": "102"})), text_response("Order #102 is pending."),
                     text_response("Do you want me to cancel order 102?"), classification=[CLASSIFICATION, KNOWLEDGE])
        self.turn("Status of 102?")
        self.assertFalse(self.turn("Can I cancel it?").awaiting_approval)  # Knowledge Agent asked
        self.assertFalse(self.is_paused())
        bad = {"action": "cancel_order", "order_id": "102", "user_id": self.alice.id,
               "session_id": "session-alice", "requested_by": "sales"}
        self.assertFalse(approval.approval_matches(bad, "102", self.alice_ctx))
        self.assertFalse(approval.execute_approved_cancellation(bad, "102", self.alice_ctx)["success"])
        self.assertEqual(self.stored_order(102).status, "Pending")


class TestSalesAgent(MultiAgentTestCase):
    LEAD_ARGS = {"product": "Office chairs", "quantity": 50, "requirements": "Delivery before March"}

    # 16. The Sales Agent creates a New lead for the AUTHENTICATED customer
    def test_create_lead(self):
        self.use_llm(call_response(("create_sales_lead", self.LEAD_ARGS)),
                     text_response("Your request has been recorded."), classification=SALES)
        result = self.turn("Please have sales follow up about 50 office chairs before March")
        lead = stored_leads()[0]
        self.assertEqual((lead.user_id, lead.product, lead.quantity, lead.status),
                         (self.alice.id, "Office chairs", 50, "New"))
        self.assertEqual(result.tools_used, ["create_sales_lead"])
        self.assertEqual(self.state()["current_lead_id"], lead.id)
        sent = function_responses(self.messages())[0].response
        self.assertIn("No sales representative has been notified", sent["note"])

    # 17. Missing essential information: no lead; the agent asks instead
    def test_missing_information(self):
        self.use_llm(call_response(("create_sales_lead", {"product": "  ", "quantity": 10})),
                     text_response("Which product are you interested in?"), classification=SALES)
        result = self.turn("I want to buy 10 of something")
        self.assertEqual(function_responses(self.messages())[0].response["error_code"], "missing_information")
        self.assertEqual(result.reply, "Which product are you interested in?")
        self.assertEqual(stored_leads(), [])
        self.assertIn("Missing argument", execute_tool("create_sales_lead", {"quantity": 5}, self.alice_ctx)["error"])

    # 18. Validation; the LLM can never choose the owner or the status
    def test_lead_validation(self):
        for args in [{"product": "Chairs", "quantity": 0}, {"product": "Chairs", "quantity": "many"},
                     {"product": "x" * 201}]:
            with self.subTest(args=args):
                self.assertEqual(execute_tool("create_sales_lead", args, self.alice_ctx)["error_code"], "invalid_input")
        for extra in [{"status": "Closed"}, {"user_id": self.bob.id}]:
            result = execute_tool("create_sales_lead", {"product": "Chairs", **extra}, self.alice_ctx)
            self.assertIn("Unexpected argument", result["error"])
        self.assertEqual(stored_leads(), [])

    # 19. No duplicates: the same open request returns the existing lead; same call twice in a turn too
    def test_duplicates(self):
        first = create_sales_lead(self.alice_ctx, "Office chairs", 50)
        again = create_sales_lead(self.alice_ctx, "Office chairs", 80)
        self.assertEqual((again["lead_id"], again["already_exists"]), (first["lead_id"], True))

        self.use_llm(call_response(("create_sales_lead", {"product": "Desks"})),
                     call_response(("create_sales_lead", {"product": "Desks"})), text_response("Done."),
                     classification=SALES)
        self.turn("Sales follow-up for desks please")
        self.assertTrue(function_responses(self.messages())[1].response["duplicate"])
        self.assertEqual(sorted(lead.product for lead in stored_leads()), ["Desks", "Office chairs"])

    # 20. Tracking: own leads only; another customer's lead looks like a missing one
    def test_lead_tracking_and_isolation(self):
        lead_id = create_sales_lead(self.alice_ctx, "Office chairs", 50)["lead_id"]
        self.assertEqual(get_lead_status(self.alice_ctx, lead_id.lower())["status"], "New")
        self.assertEqual(get_lead_status(self.alice_ctx)["count"], 1)
        self.assertEqual(get_lead_status(self.bob_ctx)["leads"], [])
        foreign = get_lead_status(self.bob_ctx, lead_id)
        self.assertEqual(foreign["error_code"], "not_found")
        self.assertNotIn("product", foreign)
        self.assertEqual(get_lead_status(self.alice_ctx, "LEAD-123")["error_code"], "invalid_input")

        # Through the agent, as Bob: the same refusal reaches the LLM
        self.use_llm(call_response(("get_lead_status", {"lead_id": lead_id})), text_response("Not found."),
                     classification=SALES)
        self.turn(f"Status of {lead_id}?", self.bob_ctx)
        self.assertEqual(function_responses(self.messages())[0].response["error_code"], "not_found")

    # 21. A database failure while saving a lead is reported, never claimed as success
    def test_lead_commit_failure(self):
        with patch.object(self.db, "commit", side_effect=OperationalError("COMMIT", {}, Exception("lost"))):
            result = create_sales_lead(self.alice_ctx, "Office chairs")
        self.assertEqual(result["error_code"], "database_error")
        self.assertEqual(stored_leads(), [])

    # 21a. seed.py --reset removes the demo customers' test leads (and nothing without --reset)
    def test_seed_reset_removes_leads(self):
        create_sales_lead(self.alice_ctx, "Office chairs")
        with SessionLocal() as db:
            self.assertEqual(seed.seed_database(db)["leads_removed"], 0)
            self.assertEqual(seed.seed_database(db, reset=True)["leads_removed"], 1)
        self.assertEqual(stored_leads(), [])


class TestSharedStateAndLimits(MultiAgentTestCase):
    # 22. Shared state survives a restart: the lead discussed is still known to the next agent
    def test_lead_context_survives_restart(self):
        self.use_llm(call_response(("create_sales_lead", {"product": "Office chairs"})),
                     text_response("Recorded."), classification=SALES)
        self.turn("Sales follow-up for office chairs please")
        lead_id = self.state()["current_lead_id"]
        self.assertEqual(self.state()["completed_tasks"][0]["agent"], "sales")
        memory.close_checkpointer()  # simulated server restart
        llm = self.use_llm(text_response("It is New."), classification=SALES)
        self.turn("What is its status?")
        self.assertIn(lead_id, llm.sent_instructions[0])
        self.assertEqual(message_texts(llm.sent_histories[0])[:2], ["Sales follow-up for office chairs please", "Recorded."])

    # 23. Agent-run limit: tasks beyond MAX_AGENT_RUNS are not run, and the reply says so
    def test_agent_run_limit(self):
        with patch.object(supervisor, "MAX_AGENT_RUNS", 2):
            llm = self.use_llm(text_response("Order part."), text_response("Policy part."), text_response("Both parts."),
                               classification=route("operations", "knowledge", "sales"))
            result = self.turn("Three things at once")
        self.assertEqual(result.agents_used, ["operations", "knowledge"])
        self.assertTrue(result.reply.endswith(supervisor.UNFINISHED_NOTE))
        self.assertNotIn(BINDINGS["sales"], llm.sent_tools)

    # 24. Handoff limit inside the graph
    def test_handoff_limit(self):
        with patch.object(supervisor, "MAX_HANDOFFS", 0):
            self.use_llm(call_response(("handoff_to_agent", {"agent": "sales", "task": "x"})),
                         text_response("Policy answer."), classification=KNOWLEDGE)
            result = self.turn("Policy and chairs")
        self.assertEqual(result.agents_used, ["knowledge"])
        self.assertEqual(function_responses(self.messages())[0].response["error_code"], "handoff_refused")

    # 25. LangGraph's recursion limit is the last safety net
    def test_recursion_limit(self):
        with patch.object(agent, "RECURSION_LIMIT", 3):
            self.use_llm(text_response("..."))
            result = self.turn("Hi")
        self.assertTrue(result.failed)
        self.assertEqual(result.reply, agent.LIMIT_REPLY)

    # 26. The supervisor's direct reply failing is a normal LLM error (turn removed from memory)
    def test_direct_reply_error(self):
        self.use_llm(ConnectionError("offline"), classification=OTHER)
        result = self.turn("Hi")
        self.assertTrue(result.failed)
        self.assertEqual(self.messages(), [])

    # 27. Escalation: one ticket per problem, even if the LLM asks twice in the same turn
    def test_escalation_single_ticket(self):
        ticket = {"order_id": "103", "issue": "Keyboard arrived broken; customer wants a human"}
        self.use_llm(call_response(("create_ticket", ticket)), call_response(("create_ticket", ticket)),
                     text_response("Support ticket created; the support team will follow up."))
        result = self.turn("My keyboard from order 103 is broken, I want a human")
        self.assertEqual(len(self.stored_tickets(self.alice.id)), 1)
        self.assertTrue(function_responses(self.messages())[1].response["duplicate"])
        self.assertIn("support team will follow up", result.reply)


class TestSalesApi(ChatTestCase):
    # 28. Read-only lead endpoints: login required, own leads only, no way to change the status
    def test_lead_endpoints(self):
        with SessionLocal() as db:
            lead_id = create_sales_lead(SimpleNamespace(db=db, user_id=self.alice.id), "Office chairs", 50)["lead_id"]
        alice, bob = self.auth_headers(self.alice), self.auth_headers(self.bob)
        self.assertEqual(self.client.get("/sales/leads").status_code, 401)
        listed = self.client.get("/sales/leads", headers=alice).json()
        self.assertEqual([(lead["lead_id"], lead["status"], lead["quantity"]) for lead in listed], [(lead_id, "New", 50)])
        self.assertEqual(self.client.get(f"/sales/leads/{lead_id}", headers=alice).json()["product"], "Office chairs")
        self.assertEqual(self.client.get("/sales/leads", headers=bob).json(), [])
        self.assertEqual(self.client.get(f"/sales/leads/{lead_id}", headers=bob).status_code, 404)
        self.assertEqual(self.client.get("/sales/leads/nonsense", headers=alice).status_code, 422)
        self.assertEqual(self.client.patch(f"/sales/leads/{lead_id}", headers=alice, json={"status": "Closed"}).status_code, 405)

    # 29. Through /chat: the response says which agents worked
    def test_chat_reports_agents(self):
        self.use_gemini(call_response(("create_sales_lead", {"product": "Office chairs", "quantity": 50})),
                        text_response("Your sales inquiry has been recorded."), classification=SALES)
        body = self.chat(self.alice, "Please ask sales to contact me about 50 office chairs").json()
        self.assertEqual(body["agents_used"], ["sales"])
        self.assertEqual(body["tools_used"], ["create_sales_lead"])
        self.assertEqual(len(self.client.get("/sales/leads", headers=self.auth_headers(self.alice)).json()), 1)


if __name__ == "__main__":
    unittest.main()
