"""SupportDesk AI - Tests for the LangGraph agent: ReAct cycle, memory and approval workflow.

The LLM is a fake LangChain chat model that returns pre-written messages (tests/helpers.py),
so these tests need no API key, no network and no API credits. The tools use the isolated
test database, the checkpoints an isolated SQLite file, and every turn runs as a signed-in user.
"""

import unittest
from unittest.mock import patch

from google.genai import errors
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_google_genai._function_utils import convert_to_genai_function_declarations
from langchain_google_genai.chat_models import GoogleRateLimitError
from sqlalchemy.exc import OperationalError

import agent
import approval
import memory
from app.database import SessionLocal
from app.models import Order
from llm import classification_input
from tests.helpers import (
    DatabaseTestCase,
    call_response,
    fake_llm,
    function_responses,
    make_graph,
    message_texts,
    text_response,
)
from specialists import SPECIALISTS, tool_definitions
from tools import LANGCHAIN_TOOLS, TOOL_DEFINITIONS, TOOL_REGISTRY, ToolContext


class AgentTestCase(DatabaseTestCase):
    # 2. Every test starts with a fresh database, a new conversation thread and no trace
    #    printing (DatabaseTestCase). Turns run as Alice unless a test says otherwise.
    def setUp(self):
        super().setUp()
        self.thread_id = memory.new_thread_id()

    def use_llm(self, *responses, **kwargs):
        """Install a fake LLM. The graph is rebuilt, but the memory (checkpoints) is kept."""
        self.llm = fake_llm(*responses, **kwargs)
        self.graph = make_graph(self.llm)
        return self.llm

    def turn(self, message, ctx=None):
        return agent.run_turn(self.graph, self.thread_id, message, ctx or self.alice_ctx)

    def state(self):
        return memory.read_state(memory.get_checkpointer(), self.thread_id)

    def messages(self):
        return self.state().get("messages", [])

    def is_paused(self):
        return bool(self.graph.get_state(memory.thread_config(self.thread_id)).interrupts)

    def set_status(self, order_id, status):
        """Change an order directly in the database (simulates a change made elsewhere)."""
        with SessionLocal() as db:
            db.get(Order, order_id).status = status
            db.commit()


class TestAgentLoop(AgentTestCase):
    # 3. No tool needed: the LLM answers directly in one iteration
    def test_no_tool_needed(self):
        self.use_llm(text_response("Hello! How can I help?"))
        result = self.turn("Hi")
        self.assertEqual(result.reply, "Hello! How can I help?")
        self.assertFalse(result.failed)
        self.assertEqual(self.state()["iteration_count"], 1)
        self.assertEqual(result.tools_used, [])

    # 4. The LangChain tools are bound PER AGENT (Day 6), and Gemini never sees ctx or user_id.
    #    The definitions go through the REAL Gemini converter of langchain-google-genai.
    def test_tools_bound(self):
        llm = self.use_llm()
        self.assertEqual(llm.bound_tools, [  # one binding per specialist, each with only its own tools
            ["search_knowledge_base", "handoff_to_agent"],
            ["get_order_status", "check_cancellation_eligibility", "cancel_order", "get_refund_status",
             "create_ticket", "handoff_to_agent"],
            ["create_sales_lead", "get_lead_status", "handoff_to_agent"],
        ])
        for tool in LANGCHAIN_TOOLS:
            properties = tool.tool_call_schema.model_json_schema()["properties"]
            self.assertNotIn("ctx", properties)
            self.assertNotIn("user_id", properties)
        declarations = convert_to_genai_function_declarations(TOOL_DEFINITIONS)[0].function_declarations
        self.assertEqual([d.name for d in declarations], list(TOOL_REGISTRY))
        for declaration in declarations:
            self.assertNotIn("ctx", declaration.parameters.properties)
        ticket = next(d for d in declarations if d.name == "create_ticket")
        self.assertEqual(sorted(ticket.parameters.required), ["issue", "order_id"])
        lead = next(d for d in declarations if d.name == "create_sales_lead")
        self.assertEqual(list(lead.parameters.required), ["product"])  # quantity / requirements optional
        for name in SPECIALISTS:  # every agent's binding converts for Gemini, incl. the handoff tool
            converted = convert_to_genai_function_declarations(tool_definitions(name))[0].function_declarations
            self.assertEqual(converted[-1].name, "handoff_to_agent")

    # 5. Multiple tool calls: act -> observe -> act -> observe -> answer (graph cycles)
    def test_multiple_tool_calls(self):
        self.use_llm(
            call_response(("get_order_status", {"order_id": "101"})),
            call_response(("create_ticket", {"order_id": "101", "issue": "Late delivery"})),
            text_response("Your order has shipped and I opened a ticket."),
        )
        result = self.turn("Order 101 is late, please open a ticket")

        self.assertEqual(result.reply, "Your order has shipped and I opened a ticket.")
        state = self.state()
        self.assertEqual(state["iteration_count"], 3)
        self.assertEqual(result.tools_used, ["get_order_status", "create_ticket"])
        self.assertEqual(state["current_order_id"], "101")

        # The real tool results were sent back to the LLM, including the real ticket ID
        sent = function_responses(self.messages())
        self.assertEqual(sent[0].response["status"], "Shipped")
        self.assertEqual(sent[1].response["ticket_id"], state["tool_results"][1]["result"]["ticket_id"])
        self.assertEqual(sent[0].id, "call-0")

    # 6. An unknown tool is rejected and the error is sent back to the LLM
    def test_unknown_tool_in_loop(self):
        self.use_llm(call_response(("delete_database", {})), text_response("Sorry, I can't do that."))
        self.turn("Delete everything")
        self.assertIn("Unknown tool", function_responses(self.messages())[0].response["error"])

    # 7. Invalid arguments are rejected and the error is sent back to the LLM
    def test_invalid_arguments_in_loop(self):
        self.use_llm(
            call_response(("get_order_status", {"order_number": "102"})),
            text_response("Could you give me your order ID?"),
        )
        self.turn("Where is my order?")
        self.assertFalse(function_responses(self.messages())[0].response["success"])

    # 8. The loop stops at MAX_ITERATIONS even if the LLM keeps calling tools
    def test_max_iterations(self):
        endless = [call_response(("get_order_status", {"order_id": "102"}))] * (agent.MAX_ITERATIONS + 1)
        llm = self.use_llm(*endless)
        result = self.turn("Where is my order 102?")
        self.assertIn("could not finish", result.reply)
        self.assertEqual(llm.agent_calls, agent.MAX_ITERATIONS)
        # The saved history stays valid: every tool call has an answer
        messages = self.messages()
        call_ids = [c["id"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]
        answered = [m.tool_call_id for m in messages if isinstance(m, ToolMessage)]
        self.assertEqual(sorted(call_ids), sorted(answered))


class TestMemory(AgentTestCase):
    # 9. The agent remembers earlier turns: "it" refers to order 102
    def test_conversation_context(self):
        llm = self.use_llm(
            text_response("Please provide your order ID."),
            call_response(("get_order_status", {"order_id": "102"})),
            text_response("Your order #102 is currently pending."),
            text_response("Yes, order #102 is eligible."),
        )
        self.turn("Where is my order?")
        self.turn("102")
        self.turn("Is it eligible?")

        # The third turn sent the whole conversation to the LLM, not just the new message
        texts = message_texts(llm.sent_histories[-1])
        self.assertEqual(texts[:3], ["Where is my order?", "Please provide your order ID.", "102"])
        self.assertEqual(texts[-1], "Is it eligible?")

        # The state still knows which order is being discussed, and tells the LLM
        self.assertEqual(self.state()["current_order_id"], "102")
        self.assertIn("#102", llm.sent_instructions[-1])

    # 10. Classification gets the previous reply as context (Day 1 + Day 2 connection)
    def test_classification_uses_context(self):
        llm = self.use_llm(text_response("Please provide your order ID."), text_response("Thanks"))
        self.turn("Where is my order?")
        self.turn("102")
        self.assertEqual(llm.classification_inputs[0], "Where is my order?")
        self.assertIn("Please provide your order ID.", llm.classification_inputs[1])
        self.assertEqual(classification_input("102", None), "102")
        self.assertEqual(self.state()["category"], "operations")


class TestApproval(AgentTestCase):
    def request_cancel(self, order_id="102"):
        """Make the fake LLM ask to cancel an order."""
        llm = self.use_llm(call_response(("cancel_order", {"order_id": order_id})))
        return llm, self.turn(f"Cancel order {order_id}")

    # 11. The LLM asking for cancel_order only creates a pending approval and pauses the graph
    def test_llm_cannot_cancel_directly(self):
        llm, result = self.request_cancel("102")
        self.assertEqual(self.stored_order(102).status, "Pending")
        self.assertEqual(self.state()["pending_approval"]["order_id"], "102")
        self.assertIn("yes or no", result.reply)
        self.assertEqual(result.pending_order_id, "102")
        self.assertTrue(self.is_paused())
        self.assertEqual(llm.agent_calls, 1)  # the graph paused instead of calling the LLM again

    # 12. Approval "yes" resumes the graph and cancels the order, without another LLM call
    def test_cancel_after_approval(self):
        llm, _ = self.request_cancel("102")
        result = self.turn("yes")
        self.assertIn("has been cancelled", result.reply)
        self.assertEqual(result.tools_used, ["cancel_order"])
        self.assertEqual(self.stored_order(102).status, "Cancelled")
        self.assertIsNone(self.state()["pending_approval"])
        self.assertFalse(self.is_paused())
        self.assertEqual(llm.agent_calls, 1)

    # 13. No approval at all: nothing is cancelled
    def test_cancel_without_approval(self):
        result = approval.execute_approved_cancellation(None, "102", self.alice_ctx)
        self.assertFalse(result["success"])
        self.assertEqual(self.stored_order(102).status, "Pending")

    # 14. Rejection leaves the order unchanged and clears the approval
    def test_cancel_after_rejection(self):
        self.request_cancel("102")
        result = self.turn("no")
        self.assertIn("not cancelled", result.reply)
        self.assertIsNone(self.state()["pending_approval"])
        self.assertFalse(approval.execute_approved_cancellation(self.state()["pending_approval"], "102", self.alice_ctx)["success"])
        self.assertEqual(self.stored_order(102).status, "Pending")

    # 15. An approval for order 102 cannot cancel order 105
    def test_approval_for_wrong_order(self):
        self.request_cancel("102")
        result = approval.execute_approved_cancellation(self.state()["pending_approval"], "105", self.alice_ctx)
        self.assertFalse(result["success"])
        self.assertEqual(self.stored_order(105).status, "Pending")
        self.assertEqual(self.stored_order(102).status, "Pending")

    # 16. An approval can only be used once: a second "yes" is just a normal message
    def test_approval_cannot_be_reused(self):
        self.request_cancel("102")
        self.assertIn("has been cancelled", self.turn("yes").reply)
        self.set_status(102, "Pending")  # even if the order became cancellable again...
        self.use_llm(text_response("Yes to what?"))
        self.assertEqual(self.turn("yes").reply, "Yes to what?")
        self.assertEqual(self.stored_order(102).status, "Pending")

    # 17. Eligibility is checked again right before cancelling
    def test_revalidation_before_cancel(self):
        self.request_cancel("102")
        self.set_status(102, "Shipped")  # the order shipped while we waited
        result = self.turn("yes")
        self.assertIn("could not be cancelled", result.reply)
        self.assertEqual(self.stored_order(102).status, "Shipped")

    # 18. An ineligible order never creates a pending approval
    def test_ineligible_order(self):
        self.use_llm(
            call_response(("cancel_order", {"order_id": "101"})),
            text_response("Sorry, order #101 has already shipped."),
        )
        result = self.turn("Cancel order 101")
        self.assertFalse(result.awaiting_approval)
        self.assertFalse(function_responses(self.messages())[0].response["success"])
        self.assertEqual(self.stored_order(101).status, "Shipped")

    # 19. A reply that is not yes/no withdraws the approval and is handled as a new request
    def test_unclear_reply(self):
        self.request_cancel("102")
        llm = self.use_llm(call_response(("get_order_status", {"order_id": "101"})),
                           text_response("Order #101 has shipped."))
        result = self.turn("What is order 101?")
        self.assertEqual(result.reply, "Order #101 has shipped.")
        self.assertIsNone(self.state()["pending_approval"])
        self.assertFalse(self.is_paused())
        self.assertEqual(self.stored_order(102).status, "Pending")
        self.assertEqual(message_texts(llm.sent_histories[0])[-1], "What is order 101?")


class TestApiErrors(AgentTestCase):
    # 20. LLM API errors give a readable message and leave memory unchanged
    def test_api_failures(self):
        rate_limit = GoogleRateLimitError("quota")
        rate_limit.__cause__ = errors.ClientError(429, {"error": {"message": "quota"}})
        cases = {
            "rate limit": (errors.ClientError(429, {"error": {"message": "quota"}}), "rate limit", 429),
            "rate limit (LangChain error)": (rate_limit, "rate limit", 429),
            "unavailable": (errors.ServerError(503, {"error": {"message": "overloaded"}}), "temporarily unavailable", 503),
            "timeout": (errors.ServerError(504, {"error": {"message": "deadline"}}), "timed out", 504),
            "server error": (errors.ServerError(500, {"error": {"message": "internal"}}), "server error", 500),
            "no network": (ConnectionError("no route"), "could not be reached", None),
        }
        for name, (error, expected, status) in cases.items():
            with self.subTest(name):
                self.use_llm(error)
                result = self.turn("Where is order 102?")
                self.assertIn(expected, result.reply)
                self.assertTrue(result.failed)
                self.assertEqual(result.error_status, status)
                self.assertEqual(self.messages(), [])

    # 21. An error after a tool call also removes the whole turn from memory
    def test_failure_mid_loop(self):
        self.use_llm(text_response("Hi!"))
        self.turn("Hello")
        self.use_llm(
            call_response(("get_order_status", {"order_id": "102"})),
            errors.ServerError(503, {"error": {"message": "overloaded"}}),
        )
        self.assertTrue(self.turn("Where is order 102?").failed)
        self.assertEqual(message_texts(self.messages()), ["Hello", "Hi!"])


class TestDay4Security(AgentTestCase):
    """Day 4: the approval is bound to user + session + action + order, and ownership is
    enforced inside the tools, whatever the LLM asks for."""

    def request_cancel(self, order_id="102"):
        self.use_llm(call_response(("cancel_order", {"order_id": order_id})))
        return self.turn(f"Cancel order {order_id}")

    # 22. The pending approval records the authenticated user and the session
    def test_approval_bound_to_user_and_session(self):
        self.request_cancel("102")
        pending = self.state()["pending_approval"]
        self.assertEqual((pending["user_id"], pending["session_id"]), (self.alice.id, "session-alice"))

    # 23. The same approval cannot be used by another user or from another session
    def test_approval_rejected_for_other_user_or_session(self):
        self.request_cancel("102")
        pending = self.state()["pending_approval"]
        other_session = ToolContext(db=self.db, user_id=self.alice.id, session_id="another-session")
        for ctx in [self.bob_ctx, other_session]:
            with self.subTest(session=ctx.session_id):
                self.assertFalse(approval.execute_approved_cancellation(pending, "102", ctx)["success"])
                # Resuming the paused graph as someone else is refused too
                result = self.turn("yes", ctx)
                self.assertIn("no pending approval for you", result.reply)
                self.assertTrue(self.is_paused())  # still waiting for the real owner
        self.assertEqual(self.stored_order(102).status, "Pending")
        self.assertIn("has been cancelled", self.turn("yes").reply)

    # 24. The LLM asking to cancel another customer's order never creates an approval
    def test_cannot_request_cancel_of_foreign_order(self):
        self.use_llm(
            call_response(("cancel_order", {"order_id": "202"})),
            text_response("I could not find that order on your account."),
        )
        result = self.turn("Cancel order 202")
        self.assertFalse(result.awaiting_approval)
        self.assertEqual(function_responses(self.messages())[0].response["error_code"], "not_found")
        self.assertEqual(self.stored_order(202).status, "Pending")

    # 25. Ownership is checked again at approval time (the order changed hands meanwhile)
    def test_ownership_revalidated_before_cancel(self):
        self.request_cancel("102")
        with SessionLocal() as db:
            db.get(Order, 102).user_id = self.bob.id
            db.commit()
        result = self.turn("yes")
        self.assertIn("could not be cancelled", result.reply)
        self.assertEqual(self.stored_order(102).status, "Pending")

    # 26. If saving the cancellation fails, the customer is NOT told it worked
    def test_commit_failure_during_approved_cancel(self):
        self.request_cancel("102")
        error = OperationalError("COMMIT", {}, Exception("connection lost"))
        with patch.object(self.db, "commit", side_effect=error):
            result = self.turn("yes")
        self.assertIn("could not be cancelled", result.reply)
        self.assertNotIn("Done", result.reply)
        self.assertEqual(self.stored_order(102).status, "Pending")

    # 27. Tool calls in the graph only see the signed-in user's orders
    def test_agent_tools_scoped_to_user(self):
        self.use_llm(
            call_response(("get_order_status", {"order_id": "201"}), ("get_order_status", {"order_id": "102"})),
            text_response("..."),
        )
        self.turn("Status of 201 and 102?")
        sent = function_responses(self.messages())
        self.assertEqual(sent[0].response["error_code"], "not_found")
        self.assertNotIn("item", sent[0].response)
        self.assertEqual(sent[1].response["status"], "Pending")

    # 28. The customer's message is stored as typed (never re-written by the LLM)
    def test_customer_message_kept(self):
        self.use_llm(text_response("Hi"))
        self.turn("Hello there")
        self.assertIsInstance(self.messages()[0], HumanMessage)
        self.assertEqual(self.messages()[0].text, "Hello there")


if __name__ == "__main__":
    unittest.main()
