"""SupportDesk AI - Day 5 + 6 tests: graph structure, conditional routing, checkpoint persistence,
interrupt/resume, approval security, thread isolation and error handling.

The LLM is the fake LangChain chat model (tests/helpers.py); checkpoints go to the isolated
test SQLite file.
"""

import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END

import agent
import approval
import memory
from app import config
from tests.helpers import call_response, function_responses, message_texts, text_response
from tests.test_agent import AgentTestCase


class TestGraphStructure(AgentTestCase):
    # 1. Day 6: the graph has the supervisor, the three specialists, the shared tools node,
    #    and the ReAct cycle specialist -> tools -> the same specialist
    def test_nodes_and_edges(self):
        self.use_llm()
        drawing = self.graph.get_graph()
        agents = ["knowledge_agent", "operations_agent", "sales_agent"]
        self.assertEqual(
            set(drawing.nodes) - {"__start__", "__end__"},
            {"supervisor", "dispatch", *agents, "tools", "final_response", "ask_approval", "human_approval",
             "handle_error"},
        )
        edges = {(edge.source, edge.target) for edge in drawing.edges}
        expected = [("__start__", "supervisor"), ("supervisor", "dispatch"), ("dispatch", "final_response"),
                    ("final_response", "__end__"), ("tools", "ask_approval"), ("ask_approval", "human_approval"),
                    ("handle_error", "__end__")]
        for node in agents:
            expected += [("dispatch", node), (node, "tools"), ("tools", node), (node, "dispatch")]
        for edge in expected:
            self.assertIn(edge, edges)
        self.assertIn("human_approval", drawing.draw_mermaid())

    # 2. The checkpointer is the persistent SQLite saver, in the configured (test) file
    def test_checkpointer(self):
        self.use_llm()
        self.assertIs(self.graph.checkpointer, memory.get_checkpointer())
        self.assertTrue(config.CHECKPOINT_DB_PATH.exists())


class TestRouting(unittest.TestCase):
    """3. The conditional edges, tested as plain functions."""

    def test_route_after_supervisor(self):
        self.assertEqual(agent.route_after_supervisor({"error": None}), "dispatch")
        self.assertEqual(agent.route_after_supervisor({"error": {"message": "x", "status": 429}}), "handle_error")

    def test_route_after_dispatch(self):
        self.assertEqual(agent.route_after_dispatch({"active_agent": "sales"}), "sales_agent")
        self.assertEqual(agent.route_after_dispatch({"active_agent": None}), "final_response")
        self.assertEqual(agent.route_after_dispatch({"active_agent": "admin"}), "final_response")  # invalid name

    def test_route_after_agent(self):
        # still working (tool calls) -> tools; finished -> dispatch; error -> handle_error
        self.assertEqual(agent.route_after_agent({"active_agent": "operations"}), "tools")
        self.assertEqual(agent.route_after_agent({"active_agent": None}), "dispatch")
        self.assertEqual(agent.route_after_agent({"active_agent": "operations", "error": {"message": "x"}}),
                         "handle_error")
        self.assertEqual(agent.route_after_agent({"active_agent": "operations", "pending_approval": {"order_id": "1"}}),
                         "ask_approval")

    def test_route_after_tools_and_final(self):
        pending = {"order_id": "102"}
        self.assertEqual(agent.route_after_tools({"active_agent": "knowledge", "pending_approval": None}),
                         "knowledge_agent")  # back to the SAME agent
        self.assertEqual(agent.route_after_tools({"active_agent": "operations", "pending_approval": pending}),
                         "ask_approval")
        self.assertEqual(agent.route_after_final({"error": None}), END)
        self.assertEqual(agent.route_after_final({"error": {"message": "x"}}), "handle_error")

    def test_confirmation_detection(self):
        self.assertTrue(approval.asks_for_cancellation_confirmation("Do you want me to cancel order #102?"))
        self.assertTrue(approval.asks_for_cancellation_confirmation("Would you like me to cancel it?"))
        self.assertFalse(approval.asks_for_cancellation_confirmation("Order #102 has been cancelled."))
        self.assertFalse(approval.asks_for_cancellation_confirmation("Would you like a ticket?"))


class TestCheckpointPersistence(AgentTestCase):
    def restart(self):
        """Simulate a server restart: close the checkpoint file and open it again."""
        memory.close_checkpointer()

    # 4. A conversation survives a restart: the new graph instance sees the old messages
    def test_memory_survives_restart(self):
        self.use_llm(text_response("Please provide your order ID."))
        self.turn("Where is my order?")
        self.restart()
        llm = self.use_llm(text_response("Thanks!"))
        self.turn("102")
        self.assertEqual(message_texts(llm.sent_histories[0]), ["Where is my order?", "Please provide your order ID.", "102"])

    # 5. A paused approval survives a restart and can still be approved (interrupt -> resume)
    def test_approval_survives_restart(self):
        self.use_llm(call_response(("cancel_order", {"order_id": "102"})))
        self.turn("Cancel order 102")
        self.restart()
        llm = self.use_llm()
        self.assertTrue(memory.is_waiting_for_approval(memory.get_checkpointer(), self.thread_id))
        result = self.turn("yes")
        self.assertIn("has been cancelled", result.reply)
        self.assertEqual(self.stored_order(102).status, "Cancelled")
        self.assertEqual(llm.agent_calls + llm.classification_calls, 0)  # no LLM call to approve

    # 6. The interrupt carries the approval details for the client
    def test_interrupt_payload(self):
        self.use_llm(call_response(("cancel_order", {"order_id": "105"})))
        self.turn("Cancel order 105")
        interrupts = self.graph.get_state(memory.thread_config(self.thread_id)).interrupts
        self.assertEqual(len(interrupts), 1)
        self.assertEqual(interrupts[0].value["type"], "cancel_order_approval")
        self.assertEqual(interrupts[0].value["order_id"], "105")
        self.assertIn("refund of $149.99", interrupts[0].value["question"])

    # 7. Threads are isolated: another thread sees nothing; a deleted thread is empty
    def test_thread_isolation_and_delete(self):
        self.use_llm(text_response("Hi Alice"), text_response("Hi Bob"))
        self.turn("My secret note: blue")
        other_thread = memory.new_thread_id()
        agent.run_turn(self.graph, other_thread, "Hello", self.bob_ctx)
        self.assertEqual(message_texts(self.llm.sent_histories[1]), ["Hello"])

        memory.delete_thread(memory.get_checkpointer(), self.thread_id)
        self.assertEqual(self.state(), {})
        self.assertEqual(memory.read_conversation(memory.get_checkpointer(), other_thread),
                         [("customer", "Hello"), ("assistant", "Hi Bob")])


class TestInformalConfirmation(AgentTestCase):
    """8. Day 5 fix: the LLM asked "Do you want me to cancel it?" itself, without cancel_order."""

    def informal_question(self, order_id, question):
        self.use_llm(call_response(("get_order_status", {"order_id": order_id})), text_response(question))
        return self.turn(f"Status of order {order_id}?")

    # 8a. The informal question becomes a FORMAL pending approval, so "yes" really works
    def test_informal_question_becomes_formal_approval(self):
        result = self.informal_question("102", "Your order #102 is pending. Do you want me to cancel it?")
        self.assertTrue(result.awaiting_approval)
        self.assertIn("Please reply yes or no", result.reply)
        self.assertTrue(self.is_paused())
        pending = self.state()["pending_approval"]
        self.assertEqual((pending["order_id"], pending["user_id"]), ("102", self.alice.id))
        self.assertEqual(self.stored_order(102).status, "Pending")

        self.assertIn("has been cancelled", self.turn("yes").reply)
        self.assertEqual(self.stored_order(102).status, "Cancelled")

    # 8b. Ineligible order: the LLM's text is kept and nothing waits for approval
    def test_informal_question_for_ineligible_order(self):
        result = self.informal_question("101", "Order #101 has shipped. Would you like me to cancel it anyway?")
        self.assertFalse(result.awaiting_approval)
        self.assertIn("anyway", result.reply)
        self.assertFalse(self.is_paused())

    # 8c. No order discussed: nothing to approve
    def test_informal_question_without_order(self):
        self.use_llm(text_response("Which order do you want me to cancel? Do you want to confirm it?"))
        result = self.turn("I want to cancel something")
        self.assertFalse(result.awaiting_approval)

    # 8d. A "yes" without a formal approval can never cancel by itself
    def test_yes_without_formal_approval(self):
        self.use_llm(text_response("Yes to what?"))
        self.assertEqual(self.turn("yes").reply, "Yes to what?")
        self.assertEqual(self.stored_order(102).status, "Pending")


class TestApprovalSecurity(AgentTestCase):
    # 9. Two cancel_order calls in one LLM message: only ONE approval, never two at once
    def test_one_approval_at_a_time(self):
        self.use_llm(call_response(("cancel_order", {"order_id": "102"}), ("cancel_order", {"order_id": "105"})))
        result = self.turn("Cancel 102 and 105")
        self.assertEqual(result.pending_order_id, "102")
        second = function_responses(self.messages())[1].response
        self.assertFalse(second["success"])
        self.turn("yes")
        self.assertEqual((self.stored_order(102).status, self.stored_order(105).status), ("Cancelled", "Pending"))

    # 10. The LLM cannot pass a user ID to cancel_order
    def test_llm_cannot_choose_user_for_cancel(self):
        self.use_llm(call_response(("cancel_order", {"order_id": "202", "user_id": self.bob.id})),
                     text_response("I can't do that."))
        result = self.turn("Cancel order 202 for Bob")
        self.assertFalse(result.awaiting_approval)
        self.assertIn("Unexpected argument", function_responses(self.messages())[0].response["error"])
        self.assertEqual(self.stored_order(202).status, "Pending")

    # 11. The informal-question path also checks ownership (Bob's order 202 discussed by Alice)
    def test_informal_path_checks_ownership(self):
        self.use_llm(call_response(("get_order_status", {"order_id": "102"})),
                     text_response("Do you want me to cancel it?"))
        self.turn("Status of 102?", self.bob_ctx)  # 102 is Alice's: not found for Bob
        self.assertIsNone(self.state().get("current_order_id"))
        self.assertFalse(self.is_paused())

    # 12. Cancellation and refund are saved together after "yes" (atomic, tools.py 5)
    def test_cancel_and_refund_together(self):
        self.use_llm(call_response(("cancel_order", {"order_id": "105"})))
        self.turn("Cancel order 105")
        result = self.turn("yes")
        record = self.state()["tool_results"][0]["result"]
        self.assertEqual((record["status"], record["payment_status"]), ("Cancelled", "Refund Pending"))
        self.assertEqual(record["refund"]["status"], "Initiated")
        self.assertIn("has been initiated", result.reply)


class TestErrorHandling(AgentTestCase):
    # 13. A classification API failure is handled like any LLM error (turn removed)
    def test_classification_api_error(self):
        llm = self.use_llm(classification=ConnectionError("offline"))
        result = self.turn("Hi")
        self.assertTrue(result.failed)
        self.assertEqual(llm.agent_calls, 0)
        self.assertEqual(self.messages(), [])

    # 14. An invalid classification is skipped: the agent still answers
    def test_invalid_classification_skipped(self):
        self.use_llm(text_response("Hello!"), classification={"category": "billing", "intent": "x", "priority": "low"})
        result = self.turn("Hi")
        self.assertEqual(result.reply, "Hello!")
        self.assertIsNone(self.state()["category"])

    # 15. An empty LLM answer becomes a polite fallback (and is not kept in memory)
    def test_empty_answer(self):
        self.use_llm(AIMessage(content=""))
        result = self.turn("Hi")
        self.assertEqual(result.reply, agent.FALLBACK_REPLY)
        self.assertEqual(message_texts(self.messages()), ["Hi", agent.FALLBACK_REPLY])

    # 16. After an error the conversation goes on normally
    def test_recovery_after_error(self):
        self.use_llm(ConnectionError("offline"))
        self.assertTrue(self.turn("Hi").failed)
        self.use_llm(text_response("Hello again!"))
        result = self.turn("Hi")
        self.assertFalse(result.failed)
        self.assertEqual(message_texts(self.messages()), ["Hi", "Hello again!"])

    # 17. A crashing tool does not crash the graph: the LLM receives a tool_error result
    def test_tool_crash(self):
        self.use_llm(call_response(("cancel_order", {"order_id": "102"})), text_response("Sorry."))
        with patch.object(self.db, "scalars", side_effect=RuntimeError("db down")):
            result = self.turn("Cancel 102")
        self.assertEqual(function_responses(self.messages())[0].response["error_code"], "tool_error")
        self.assertFalse(result.awaiting_approval)

    # 18. The human approval node is the only place that answers yes/no; it never calls the LLM
    def test_reject_has_no_llm_call(self):
        self.use_llm(call_response(("cancel_order", {"order_id": "102"})))
        self.turn("Cancel 102")
        llm = self.use_llm()
        self.turn("no")
        self.assertEqual(llm.agent_calls + llm.classification_calls, 0)
        self.assertEqual(message_texts(self.messages())[-2:], ["no", "Okay, I have not cancelled order #102. It remains unchanged."])
        self.assertIsInstance(self.messages()[-2], HumanMessage)


if __name__ == "__main__":
    unittest.main()
