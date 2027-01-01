"""SupportDesk AI - Tests for payments and SIMULATED refunds.

Covers: refund initiation on cancellation (same transaction), unpaid orders, duplicate
prevention, refund tracking, ownership, the agent's wording, the /refunds API and the seed.
The LLM is a fake LangChain chat model; the database is the isolated test database.
"""

import unittest
from unittest.mock import patch

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, OperationalError

import memory
import seed
from app.database import SessionLocal
from app.models import Order, Refund
from tests.helpers import call_response, function_responses, text_response
from tests.test_agent import AgentTestCase
from tests.test_api_chat import ChatTestCase
from tools import cancel_order, check_cancellation_eligibility, execute_tool, get_order_status, get_refund_status

MONEY_MOVED_WORDS = ("transferred", "refunded to your", "has been refunded", "you have received", "credited")


def refunds_for(order_id):
    with SessionLocal() as db:
        return list(db.scalars(select(Refund).where(Refund.order_id == order_id)))


class TestRefundTools(AgentTestCase):
    # 1. Payment details are part of the order (answers "how did I pay?")
    def test_order_payment_details(self):
        result = get_order_status(self.alice_ctx, "105")
        self.assertEqual((result["amount"], result["currency"]), ("149.99", "USD"))
        self.assertEqual((result["payment_method"], result["payment_status"]), ("Apple Pay", "Paid"))

    # 2. Eligibility says whether a refund would follow (paid) or not (unpaid / not eligible)
    def test_eligibility_refund_flag(self):
        paid = check_cancellation_eligibility(self.alice_ctx, "102")
        unpaid = check_cancellation_eligibility(self.alice_ctx, "106")
        shipped = check_cancellation_eligibility(self.alice_ctx, "101")
        self.assertEqual((paid["refund_on_cancel"], paid["refund_amount"]), (True, "24.99"))
        self.assertEqual((unpaid["refund_on_cancel"], unpaid["refund_amount"]), (False, None))
        self.assertFalse(shipped["refund_on_cancel"])

    # 3. Cancelling a paid order initiates a refund of the full amount to the original method
    def test_cancel_paid_order_initiates_refund(self):
        result = cancel_order(self.alice_ctx, "102")
        self.assertTrue(result["success"])
        refund = result["refund"]
        self.assertEqual((refund["amount"], refund["payment_method"], refund["status"]), ("24.99", "Mastercard", "Initiated"))
        self.assertFalse(refund["money_returned"])
        self.assertIn("NOT been returned", refund["status_meaning"])
        self.assertTrue(refund["refund_id"].startswith("RFD-"))

        stored = self.stored_order(102)
        self.assertEqual((stored.status, stored.payment_status), ("Cancelled", "Refund Pending"))
        self.assertEqual([r.id for r in refunds_for(102)], [refund["refund_id"]])

    # 4. Cancelling an unpaid order creates no refund
    def test_cancel_unpaid_order_no_refund(self):
        result = cancel_order(self.alice_ctx, "106")
        self.assertTrue(result["success"])
        self.assertIsNone(result["refund"])
        self.assertIn("no payment was taken", result["refund_note"])
        self.assertEqual(self.stored_order(106).payment_status, "Unpaid")
        self.assertEqual(refunds_for(106), [])

    # 5. Cancellation and refund are ONE transaction: a failed commit saves neither
    def test_cancel_and_refund_atomic(self):
        error = OperationalError("COMMIT", {}, Exception("connection lost"))
        with patch.object(self.db, "commit", side_effect=error):
            result = cancel_order(self.alice_ctx, "102")
        self.assertEqual(result["error_code"], "database_error")
        stored = self.stored_order(102)
        self.assertEqual((stored.status, stored.payment_status), ("Pending", "Paid"))
        self.assertEqual(refunds_for(102), [])

    # 6. No duplicate refunds: a second cancellation fails and still only one refund exists
    def test_no_duplicate_refund(self):
        cancel_order(self.alice_ctx, "102")
        second = cancel_order(self.alice_ctx, "102")
        self.assertEqual(second["error_code"], "not_eligible")
        self.assertEqual(len(refunds_for(102)), 1)

    # 7. Even if a refund row already exists for a Pending order, no second one is created
    def test_existing_refund_is_kept(self):
        with SessionLocal() as db:
            db.add(Refund(id="RFD-EXISTING", order_id=105, amount=149.99, payment_method="Apple Pay",
                          status="Initiated", reason="Created earlier"))
            db.commit()
        self.assertTrue(cancel_order(self.alice_ctx, "105")["success"])
        self.assertEqual([r.id for r in refunds_for(105)], ["RFD-EXISTING"])

    # 8. The database itself rejects a second refund for the same order (unique order_id)
    def test_database_unique_refund_per_order(self):
        with SessionLocal() as db:
            db.add(Refund(id="RFD-DUPLICATE", order_id=104, amount=1, payment_method="Visa",
                          status="Initiated", reason="duplicate"))
            with self.assertRaises(IntegrityError):
                db.commit()

    # 9. Refund tracking: completed, processing, none, other customer's order
    def test_get_refund_status(self):
        completed = get_refund_status(self.alice_ctx, "104")
        self.assertEqual((completed["status"], completed["money_returned"]), ("Completed", True))
        processing = get_refund_status(self.bob_ctx, "204")
        self.assertEqual((processing["status"], processing["money_returned"]), ("Processing", False))
        none = get_refund_status(self.alice_ctx, "102")
        self.assertEqual((none["success"], none["refund_found"]), (True, False))
        foreign = get_refund_status(self.alice_ctx, "204")
        self.assertEqual(foreign["error_code"], "not_found")
        self.assertNotIn("amount", foreign)
        # The LLM cannot pick the user through the registry
        injected = execute_tool("get_refund_status", {"order_id": "204", "user_id": self.bob.id}, self.alice_ctx)
        self.assertIn("Unexpected argument", injected["error"])


class TestRefundAgent(AgentTestCase):
    def request_cancel(self, order_id):
        self.use_llm(call_response(("cancel_order", {"order_id": order_id})))
        return self.turn(f"Cancel {order_id}").reply

    # 10. The approval question announces the refund for a paid order, not for an unpaid one
    def test_approval_question_mentions_refund(self):
        self.assertIn("refund of $24.99", self.request_cancel("102"))
        self.thread_id = memory.new_thread_id()  # a new conversation
        question = self.request_cancel("106")
        self.assertNotIn("refund", question.lower())
        self.assertIn("yes or no", question)

    # 11. After "yes": refund INITIATED, never described as money already transferred
    def test_confirmation_wording(self):
        self.request_cancel("102")
        reply = self.turn("yes").reply
        self.assertIn("has been cancelled", reply)
        self.assertIn("has been initiated", reply)
        self.assertIn("not been paid out yet", reply)
        self.assertTrue(all(word not in reply.lower() for word in MONEY_MOVED_WORDS))
        self.assertEqual(len(refunds_for(102)), 1)
        self.assertEqual(self.state()["tool_results"][-1]["result"]["refund"]["status"], "Initiated")

    # 12. Unpaid order: the confirmation says that no refund is needed
    def test_confirmation_unpaid(self):
        self.request_cancel("106")
        reply = self.turn("yes").reply
        self.assertIn("No refund is needed", reply)
        self.assertEqual(refunds_for(106), [])

    # 13. get_refund_status in the agent loop only sees the signed-in user's refunds
    def test_agent_refund_tool_scoped(self):
        self.use_llm(
            call_response(("get_refund_status", {"order_id": "104"}), ("get_refund_status", {"order_id": "204"})),
            text_response("Refund for #104 is completed; #204 was not found on your account."),
        )
        self.turn("Refund status of 104 and 204?")
        own, foreign = (r.response for r in function_responses(self.messages()))
        self.assertEqual(own["status"], "Completed")
        self.assertEqual(foreign["error_code"], "not_found")


class TestRefundApi(ChatTestCase):
    # 14. /refunds lists only the customer's own refunds; login required
    def test_list_refunds(self):
        alice = self.client.get("/refunds", headers=self.auth_headers(self.alice)).json()
        bob = self.client.get("/refunds", headers=self.auth_headers(self.bob)).json()
        self.assertEqual([r["refund_id"] for r in alice], ["RFD-DEMO0104"])
        self.assertEqual([r["refund_id"] for r in bob], ["RFD-DEMO0204"])
        self.assertEqual(alice[0]["status"], "Completed")
        self.assertEqual(self.client.get("/refunds").status_code, 401)
        self.assertEqual(self.client.get("/refunds/RFD-DEMO0104").status_code, 401)

    # 15. One refund by ID or by order: own -> 200, other customer's or none -> 404
    def test_read_refund(self):
        alice = self.auth_headers(self.alice)
        self.assertEqual(self.client.get("/refunds/RFD-DEMO0104", headers=alice).status_code, 200)
        self.assertEqual(self.client.get("/refunds/rfd-demo0104", headers=alice).status_code, 200)
        self.assertEqual(self.client.get("/refunds/RFD-DEMO0204", headers=alice).status_code, 404)
        self.assertEqual(self.client.get("/orders/104/refund", headers=alice).json()["refund_id"], "RFD-DEMO0104")
        self.assertEqual(self.client.get("/orders/102/refund", headers=alice).status_code, 404)  # no refund
        self.assertEqual(self.client.get("/orders/204/refund", headers=alice).status_code, 404)  # Bob's order

    # 16. Cancelling via the API returns the initiated refund; a second cancel is refused (409)
    def test_cancel_endpoint_refund(self):
        alice = self.auth_headers(self.alice)
        body = self.client.post("/orders/102/cancel", headers=alice).json()
        self.assertEqual((body["status"], body["payment_status"]), ("Cancelled", "Refund Pending"))
        self.assertEqual((body["refund"]["status"], body["refund"]["money_returned"]), ("Initiated", False))
        listed = [r["refund_id"] for r in self.client.get("/refunds", headers=alice).json()]
        self.assertIn(body["refund"]["refund_id"], listed)

        self.assertEqual(self.client.post("/orders/102/cancel", headers=alice).status_code, 409)
        self.assertEqual(len(refunds_for(102)), 1)

    # 17. Unpaid order via the API: cancelled, no refund; Bob cannot cancel Alice's order
    def test_cancel_endpoint_unpaid_and_foreign(self):
        body = self.client.post("/orders/106/cancel", headers=self.auth_headers(self.alice)).json()
        self.assertIsNone(body["refund"])
        self.assertIn("no payment was taken", body["refund_note"])
        self.assertEqual(self.client.post("/orders/105/cancel", headers=self.auth_headers(self.bob)).status_code, 404)
        self.assertEqual(refunds_for(105), [])

    # 18. Full chat flow: cancel -> approve -> refund initiated -> ask for the refund status
    def test_chat_cancel_and_track_refund(self):
        first = self.start_cancellation(self.alice, "105")
        self.assertIn("refund of $149.99", first["reply"])
        done = self.chat(self.alice, "yes", first["session_id"]).json()
        self.assertIn("has been initiated", done["reply"])
        refund_id = refunds_for(105)[0].id

        gemini = self.use_gemini(
            call_response(("get_refund_status", {"order_id": "105"})),
            text_response("Your refund has been initiated."),
        )
        body = self.chat(self.alice, "Where is my refund?", first["session_id"]).json()
        self.assertEqual(body["tools_used"], ["get_refund_status"])
        sent = function_responses(gemini.sent_histories[-1])[-1].response
        self.assertEqual((sent["refund_id"], sent["status"], sent["money_returned"]), (refund_id, "Initiated", False))


class TestRefundSeed(AgentTestCase):
    # 19. The seed creates the demo refunds once; --reset removes test refunds and restores orders
    def test_seed_refunds_and_reset(self):
        with SessionLocal() as db:
            self.assertEqual(seed.seed_database(db)["refunds_created"], 0)  # already seeded: idempotent
            self.assertEqual(db.scalar(select(func.count()).select_from(Refund)), 2)

        cancel_order(self.alice_ctx, "102")
        with SessionLocal() as db:
            stats = seed.seed_database(db, reset=True)
        self.assertEqual(stats["refunds_removed"], 1)
        self.assertEqual(refunds_for(102), [])
        stored = self.stored_order(102)
        self.assertEqual((stored.status, stored.payment_status), ("Pending", "Paid"))
        self.assertEqual([r.status for r in refunds_for(104)], ["Completed"])

    # 20. Migration placeholders (amount 0.00, method "Unknown") are filled in by the seed
    def test_seed_fills_payment_details(self):
        with SessionLocal() as db:
            order = db.get(Order, 101)
            order.amount, order.payment_method = 0, "Unknown"
            db.commit()
            seed.seed_database(db)
        stored = self.stored_order(101)
        self.assertEqual((f"{stored.amount:.2f}", stored.payment_method), ("29.99", "Visa"))


if __name__ == "__main__":
    unittest.main()
