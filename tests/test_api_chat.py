"""SupportDesk AI - API tests: authenticated chat, memory, RAG, approvals and session isolation.

The LLM is a fake LangChain chat model (tests/helpers.py) inside the REAL LangGraph agent.
Classification requests are answered automatically; the agent's responses are scripted per test.
"""

import unittest
from unittest.mock import patch

from google.genai import errors
from sqlalchemy import select

import memory
from app.database import SessionLocal
from app.dependencies import get_agent_graph
from app.main import app
from app.models import ChatSession
from app.sessions import MAX_SESSIONS_PER_USER
from tests.helpers import KNOWLEDGE, call_response, fake_llm, function_responses, make_graph, message_texts, text_response
from tests.test_api_auth import ApiTestCase

KB_RESULT = {
    "success": True, "query": "refund time", "found": True,
    "results": [{"source": "refund_policy.md (Refund Processing Times)",
                 "text": "Refund Policy - Refund Processing Times\nApproved refunds are issued within 5 to 7 business days.",
                 "similarity": 0.71}],
}
KB_NOT_FOUND = {"success": True, "query": "student discount", "found": False, "results": [],
                "message": "No relevant information was found in the company knowledge base."}


class ChatTestCase(ApiTestCase):
    def use_gemini(self, *responses, **kwargs):
        """Install a fake LLM (in a real graph with the test checkpointer) for the next requests."""
        self.gemini = fake_llm(*responses, **kwargs)
        graph = make_graph(self.gemini)
        app.dependency_overrides[get_agent_graph] = lambda: graph
        return self.gemini

    def chat(self, user, message, session_id=None):
        body = {"message": message}
        if session_id:
            body["session_id"] = session_id
        return self.client.post("/chat", json=body, headers=self.auth_headers(user))

    def start_cancellation(self, user, order_id):
        """Alice/Bob asks to cancel; the fake Gemini requests cancel_order. Returns the response JSON."""
        self.use_gemini(call_response(("cancel_order", {"order_id": order_id})))
        response = self.chat(user, f"Cancel order {order_id}")
        self.assertEqual(response.status_code, 200)
        return response.json()


class TestChat(ChatTestCase):
    # 1. Chat needs a login; a missing Gemini key gives a clear 503
    def test_auth_and_configuration(self):
        self.assertEqual(self.client.post("/chat", json={"message": "hi"}).status_code, 401)
        response = self.chat(self.alice, "hi")  # no fake client installed, no key on the server
        self.assertEqual(response.status_code, 503)
        self.assertIn("GEMINI_API_KEY", response.json()["detail"])
        self.use_gemini()
        for message in ["", "   ", "x" * 2001]:
            self.assertEqual(self.chat(self.alice, message).status_code, 422)

    # 2. Order tracking through the agent uses the user's real database order
    def test_order_tracking(self):
        gemini = self.use_gemini(
            call_response(("get_order_status", {"order_id": "102"})),
            text_response("Your order #102 (USB-C Charger) is pending."),
        )
        response = self.chat(self.alice, "Where is my order 102?")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["session_id"])
        self.assertEqual(body["reply"], "Your order #102 (USB-C Charger) is pending.")
        self.assertEqual(body["tools_used"], ["get_order_status"])
        self.assertFalse(body["awaiting_approval"])
        sent = function_responses(gemini.sent_histories[1])[0].response
        self.assertEqual((sent["status"], sent["item"]), ("Pending", "USB-C Charger"))
        self.assertEqual(gemini.classification_calls, 1)  # Day 1 classification still runs (classify node)

    # 3. Ticket creation through the agent is saved for the right user
    def test_ticket_creation(self):
        self.use_gemini(
            call_response(("create_ticket", {"order_id": "103", "issue": "Keyboard arrived broken"})),
            text_response("I opened a ticket for you."),
        )
        body = self.chat(self.alice, "My keyboard from order 103 arrived broken").json()
        self.assertEqual(body["tools_used"], ["create_ticket"])
        tickets = self.stored_tickets(self.alice.id)
        self.assertEqual([(t.order_id, t.issue) for t in tickets], [(103, "Keyboard arrived broken")])

    # 4. RAG: retrieved chunks go to Gemini and the sources are returned to the client
    def test_rag_query(self):
        gemini = self.use_gemini(
            call_response(("search_knowledge_base", {"query": "refund time"})),
            text_response("Refunds are issued within 5 to 7 business days. Source: refund_policy.md (Refund Processing Times)"),
            classification=KNOWLEDGE,
        )
        with patch("rag.search_knowledge_base", return_value=KB_RESULT) as search:
            body = self.chat(self.alice, "How long do refunds take?").json()
        search.assert_called_once_with("refund time")
        self.assertIn("Source: refund_policy.md", body["reply"])
        self.assertEqual(body["sources"], ["refund_policy.md (Refund Processing Times)"])
        self.assertEqual(function_responses(gemini.sent_histories[1])[0].response, KB_RESULT)
        self.assertEqual(body["agents_used"], ["knowledge"])

    # 5. RAG: unavailable information -> found=false reaches Gemini, no sources returned
    def test_rag_unavailable(self):
        gemini = self.use_gemini(
            call_response(("search_knowledge_base", {"query": "student discount"})),
            text_response("I don't have information about a student discount."),
            classification=KNOWLEDGE,
        )
        with patch("rag.search_knowledge_base", return_value=KB_NOT_FOUND):
            body = self.chat(self.alice, "Do you offer a student discount?").json()
        self.assertEqual(body["sources"], [])
        self.assertFalse(function_responses(gemini.sent_histories[1])[0].response["found"])

    # 6. Gemini API errors become 429 / 503, and the failed turn is not kept in memory
    def test_gemini_errors(self):
        for error, status in [(errors.ClientError(429, {"error": {"message": "quota"}}), 429),
                              (errors.ServerError(503, {"error": {"message": "overloaded"}}), 503)]:
            with self.subTest(status=status):
                self.use_gemini(error)
                response = self.chat(self.alice, "Where is order 102?")
                self.assertEqual(response.status_code, status)
                self.assertIn("detail", response.json())
        sessions = self.client.get("/chat/sessions", headers=self.auth_headers(self.alice)).json()
        self.assertTrue(all(s["message_count"] == 0 for s in sessions))


class TestMemory(ChatTestCase):
    # 7. The same session remembers earlier messages; a new session starts empty
    def test_conversation_memory(self):
        gemini = self.use_gemini(text_response("Please share your order ID."), text_response("Thanks!"),
                                 text_response("Hello!"))
        first = self.chat(self.alice, "Where is my order?").json()
        self.chat(self.alice, "It is 102", first["session_id"])
        texts = message_texts(gemini.sent_histories[1])
        self.assertEqual(texts, ["Where is my order?", "Please share your order ID.", "It is 102"])

        other = self.chat(self.alice, "Hi").json()
        self.assertNotEqual(other["session_id"], first["session_id"])
        self.assertEqual(message_texts(gemini.sent_histories[2]), ["Hi"])

        history = self.client.get(f"/chat/sessions/{first['session_id']}", headers=self.auth_headers(self.alice)).json()
        self.assertEqual([m["role"] for m in history["messages"]], ["customer", "assistant", "customer", "assistant"])

    # 8. Two users chatting at the same time never share memory
    def test_memory_isolated_between_users(self):
        gemini = self.use_gemini(text_response("Hi Alice"), text_response("Hi Bob"))
        self.chat(self.alice, "My secret note: blue")
        self.chat(self.bob, "Hello")
        self.assertEqual(message_texts(gemini.sent_histories[1]), ["Hello"])


class TestApprovalFlow(ChatTestCase):
    # 9. Cancellation: the agent asks first; "yes" cancels and COMMITS, without another LLM call
    def test_cancel_with_approval(self):
        body = self.start_cancellation(self.alice, "102")
        self.assertTrue(body["awaiting_approval"])
        self.assertEqual(body["pending_order_id"], "102")
        self.assertEqual(self.stored_order(102).status, "Pending")

        calls_before = self.gemini.agent_calls + self.gemini.classification_calls
        response = self.chat(self.alice, "yes", body["session_id"]).json()
        self.assertIn("has been cancelled", response["reply"])
        self.assertEqual(response["tools_used"], ["cancel_order"])
        self.assertFalse(response["awaiting_approval"])
        self.assertEqual(self.stored_order(102).status, "Cancelled")
        self.assertEqual(self.gemini.agent_calls + self.gemini.classification_calls, calls_before)

    # 10. "no" leaves the order unchanged and clears the approval
    def test_cancel_rejected(self):
        body = self.start_cancellation(self.alice, "102")
        response = self.chat(self.alice, "no", body["session_id"]).json()
        self.assertIn("not cancelled", response["reply"])
        self.assertFalse(response["awaiting_approval"])
        self.assertEqual(self.stored_order(102).status, "Pending")

    # 11. The agent cannot start a cancellation for another customer's order
    def test_agent_cannot_touch_foreign_orders(self):
        gemini = self.use_gemini(
            call_response(("get_order_status", {"order_id": "202"}),
                          ("cancel_order", {"order_id": "202"}),
                          ("create_ticket", {"order_id": "202", "issue": "x"}),
                          ("get_order_status", {"order_id": "202", "user_id": self.bob.id})),
            text_response("I could not find order 202 on your account."),
        )
        body = self.chat(self.alice, "Cancel order 202 and open a ticket").json()
        self.assertFalse(body["awaiting_approval"])
        sent = function_responses(gemini.sent_histories[1])
        self.assertTrue(all(not r.response["success"] for r in sent))
        self.assertTrue(all("item" not in r.response for r in sent))  # nothing about Bob's order leaks
        self.assertIn("Unexpected argument", sent[3].response["error"])  # LLM cannot pick the user
        self.assertEqual(self.stored_order(202).status, "Pending")
        self.assertEqual(self.stored_tickets(), [])


class TestSessionIsolation(ChatTestCase):
    # 12. Another user's session ID behaves as if it did not exist (404) for every endpoint
    def test_foreign_session_access(self):
        self.use_gemini(text_response("Hi Alice"))
        alice_session = self.chat(self.alice, "Hi").json()["session_id"]
        bob = self.auth_headers(self.bob)

        self.assertEqual(self.chat(self.bob, "Hi", alice_session).status_code, 404)
        self.assertEqual(self.client.get(f"/chat/sessions/{alice_session}", headers=bob).status_code, 404)
        self.assertEqual(self.client.delete(f"/chat/sessions/{alice_session}", headers=bob).status_code, 404)
        self.assertEqual(self.client.get("/chat/sessions", headers=bob).json(), [])
        # Alice's session is still there
        self.assertEqual(self.client.get(f"/chat/sessions/{alice_session}", headers=self.auth_headers(self.alice)).status_code, 200)

    # 13. Bob's "yes" can never approve Alice's pending cancellation
    def test_approval_isolated_between_users(self):
        alice = self.start_cancellation(self.alice, "102")

        # 13a. Bob cannot answer in Alice's session
        self.assertEqual(self.chat(self.bob, "yes", alice["session_id"]).status_code, 404)
        # 13b. Bob's "yes" in his own session is just a normal message (no approval there)
        self.use_gemini(text_response("Yes to what?"))
        bob = self.chat(self.bob, "yes").json()
        self.assertEqual(bob["reply"], "Yes to what?")
        self.assertEqual(self.stored_order(102).status, "Pending")

        # 13c. Alice's approval is still waiting, and only Alice can use it
        sessions = self.client.get("/chat/sessions", headers=self.auth_headers(self.alice)).json()
        self.assertTrue(sessions[0]["awaiting_approval"])
        self.assertIn("has been cancelled", self.chat(self.alice, "yes", alice["session_id"]).json()["reply"])

    # 14. An approval is bound to its session: "yes" in another session of the SAME user does nothing
    def test_approval_isolated_between_sessions(self):
        self.start_cancellation(self.alice, "102")
        self.use_gemini(text_response("Yes to what?"))
        self.assertEqual(self.chat(self.alice, "yes").json()["reply"], "Yes to what?")
        self.assertEqual(self.stored_order(102).status, "Pending")

    # 15. Deleting a session discards its memory and pending approval
    def test_delete_session(self):
        body = self.start_cancellation(self.alice, "102")
        headers = self.auth_headers(self.alice)
        self.assertEqual(self.client.delete(f"/chat/sessions/{body['session_id']}", headers=headers).status_code, 204)
        self.assertEqual(self.chat(self.alice, "yes", body["session_id"]).status_code, 404)
        self.assertEqual(self.stored_order(102).status, "Pending")


class TestDay5Sessions(ChatTestCase):
    """Day 5: chat sessions are MySQL rows linked to LangGraph threads (checkpoints)."""

    # 16. Each session gets its own unique thread ID, owned by the user
    def test_session_has_unique_thread(self):
        self.use_gemini(text_response("Hi"), text_response("Hi again"))
        first = self.chat(self.alice, "Hi").json()["session_id"]
        second = self.chat(self.alice, "Hi").json()["session_id"]
        with SessionLocal() as db:
            rows = {row.id: row for row in db.scalars(select(ChatSession))}
        self.assertEqual({rows[first].user_id, rows[second].user_id}, {self.alice.id})
        self.assertNotEqual(rows[first].thread_id, rows[second].thread_id)
        self.assertNotIn(rows[first].thread_id, str(self.client.get("/chat/sessions", headers=self.auth_headers(self.alice)).json()))

    # 17. Conversation and pending approval survive a "server restart" (checkpoint file reopened)
    def test_persistence_across_restart(self):
        body = self.start_cancellation(self.alice, "102")
        memory.close_checkpointer()  # the next request reopens the SQLite file
        self.use_gemini()
        sessions = self.client.get("/chat/sessions", headers=self.auth_headers(self.alice)).json()
        self.assertTrue(sessions[0]["awaiting_approval"])
        reply = self.chat(self.alice, "yes", body["session_id"]).json()
        self.assertIn("has been cancelled", reply["reply"])
        self.assertEqual(self.stored_order(102).status, "Cancelled")

    # 18. Deleting a session also deletes its checkpoints
    def test_delete_removes_checkpoints(self):
        self.use_gemini(text_response("Hi"))
        session_id = self.chat(self.alice, "Hi").json()["session_id"]
        with SessionLocal() as db:
            thread_id = db.get(ChatSession, session_id).thread_id
        self.assertTrue(memory.read_conversation(memory.get_checkpointer(), thread_id))
        self.client.delete(f"/chat/sessions/{session_id}", headers=self.auth_headers(self.alice))
        self.assertEqual(memory.read_state(memory.get_checkpointer(), thread_id), {})

    # 19. The session limit per user still applies
    def test_session_limit(self):
        self.use_gemini(*[text_response("Hi")] * (MAX_SESSIONS_PER_USER + 1))
        for _ in range(MAX_SESSIONS_PER_USER):
            self.assertEqual(self.chat(self.alice, "Hi").status_code, 200)
        self.assertEqual(self.chat(self.alice, "Hi").status_code, 429)
        self.assertEqual(self.chat(self.bob, "Hi").status_code, 200)  # the limit is per user

    # 20. The informal-confirmation fix through the API: a "yes" afterwards really cancels
    def test_informal_confirmation_via_api(self):
        self.use_gemini(call_response(("get_order_status", {"order_id": "105"})),
                        text_response("Order #105 is pending. Would you like me to cancel it?"))
        body = self.chat(self.alice, "Status of order 105?").json()
        self.assertTrue(body["awaiting_approval"])
        self.assertEqual(body["pending_order_id"], "105")
        done = self.chat(self.alice, "yes", body["session_id"]).json()
        self.assertIn("has been cancelled", done["reply"])
        self.assertEqual(self.stored_order(105).status, "Cancelled")


if __name__ == "__main__":
    unittest.main()
