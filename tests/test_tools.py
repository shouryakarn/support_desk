"""SupportDesk AI - Tests for the agent tools and the tool registry (MySQL-backed since Day 4).

Runs against the isolated test database (tests/__init__.py). No API calls.
"""

import unittest
from unittest.mock import patch

from sqlalchemy.exc import OperationalError

from tests.helpers import DatabaseTestCase
from tools import (
    cancel_order,
    check_cancellation_eligibility,
    create_ticket,
    execute_tool,
    get_order_status,
)


def db_down(*_args, **_kwargs):
    raise OperationalError("COMMIT", {}, Exception("MySQL server has gone away"))


class TestOrderStatus(DatabaseTestCase):
    # 1. An existing order returns its real status from the database
    def test_status_found(self):
        result = get_order_status(self.alice_ctx, "101")
        self.assertTrue(result["success"])
        self.assertEqual(result["status"], "Shipped")
        self.assertEqual(result["item"], "Wireless Mouse")
        self.assertEqual(result["estimated_delivery"], "2026-12-29")  # JSON-friendly text

    # 2. "#102", 102 and " 102 " are all accepted as order 102
    def test_order_id_formats(self):
        for order_id in ["#102", 102, " 102 "]:
            with self.subTest(order_id=order_id):
                self.assertEqual(get_order_status(self.alice_ctx, order_id)["order_id"], "102")

    # 3. Invalid and nonexistent order IDs return an error, never a made-up status
    def test_invalid_and_missing_ids(self):
        for order_id in ["abc", "", None, "10-2", True, 12.5, "999", "1234567890123"]:
            with self.subTest(order_id=order_id):
                result = get_order_status(self.alice_ctx, order_id)
                self.assertFalse(result["success"])
                self.assertNotIn("status", result)


class TestOwnership(DatabaseTestCase):
    # 4. A customer can never read, check, cancel or ticket another customer's order
    def test_other_customers_order_is_not_found(self):
        for tool, args in [
            (get_order_status, ("201",)),
            (check_cancellation_eligibility, ("202",)),
            (cancel_order, ("202",)),
            (create_ticket, ("203", "Broken speaker")),
        ]:
            with self.subTest(tool=tool.__name__):
                result = tool(self.alice_ctx, *args)
                self.assertFalse(result["success"])
                self.assertEqual(result["error_code"], "not_found")
                self.assertNotIn("item", result)  # nothing about Bob's order leaks
        self.assertEqual(self.stored_order(202).status, "Pending")
        self.assertEqual(self.stored_tickets(), [])

    # 5. The "not found" message is identical for a missing order and someone else's order
    def test_same_error_for_missing_and_foreign(self):
        foreign = get_order_status(self.alice_ctx, "201")["error"]
        missing = get_order_status(self.alice_ctx, "999")["error"]
        self.assertEqual(foreign.replace("201", "X"), missing.replace("999", "X"))

    # 6. Bob sees his own orders
    def test_owner_can_access(self):
        self.assertEqual(get_order_status(self.bob_ctx, "201")["item"], "Portable SSD 1TB")


class TestCancellation(DatabaseTestCase):
    # 7. Only Pending orders are eligible for cancellation
    def test_eligibility(self):
        expected = {"101": False, "102": True, "103": False, "104": False}
        for order_id, eligible in expected.items():
            with self.subTest(order_id=order_id):
                self.assertEqual(check_cancellation_eligibility(self.alice_ctx, order_id)["eligible"], eligible)

    # 8. Cancelling a Pending order is COMMITTED to the database
    def test_cancel_updates_database(self):
        result = cancel_order(self.alice_ctx, "102")
        self.assertTrue(result["success"])
        self.assertEqual(self.stored_order(102).status, "Cancelled")  # read with a new session

    # 9. Cancelling a shipped order fails and leaves it unchanged
    def test_cancel_ineligible(self):
        result = cancel_order(self.alice_ctx, "101")
        self.assertFalse(result["success"])
        self.assertEqual(result["error_code"], "not_eligible")
        self.assertEqual(self.stored_order(101).status, "Shipped")

    # 10. If the commit fails, the change is rolled back and success is NOT reported
    def test_commit_failure_rolls_back(self):
        with patch.object(self.db, "commit", side_effect=db_down):
            result = cancel_order(self.alice_ctx, "102")
        self.assertFalse(result["success"])
        self.assertEqual(result["error_code"], "database_error")
        self.assertNotIn("gone away", result["error"])  # internal details are not shown
        self.assertEqual(self.stored_order(102).status, "Pending")
        self.assertEqual(get_order_status(self.alice_ctx, "102")["status"], "Pending")  # session still usable


class TestTickets(DatabaseTestCase):
    # 11. A ticket gets a unique ID and is stored in the database, linked to user and order
    def test_create_ticket(self):
        first = create_ticket(self.alice_ctx, "103", "The keyboard arrived damaged.")
        second = create_ticket(self.alice_ctx, "103", "A key is missing.")
        self.assertTrue(first["success"])
        self.assertNotEqual(first["ticket_id"], second["ticket_id"])
        stored = {t.id: t for t in self.stored_tickets()}
        self.assertEqual(stored[first["ticket_id"]].order_id, 103)
        self.assertEqual(stored[first["ticket_id"]].user_id, self.alice.id)
        self.assertEqual(stored[first["ticket_id"]].status, "Open")

    # 12. A ticket needs an existing order and a valid issue
    def test_ticket_validation(self):
        self.assertFalse(create_ticket(self.alice_ctx, "999", "Broken")["success"])
        self.assertFalse(create_ticket(self.alice_ctx, "103", "   ")["success"])
        self.assertFalse(create_ticket(self.alice_ctx, "103", "x" * 501)["success"])
        self.assertEqual(self.stored_tickets(), [])

    # 13. A failed commit creates no ticket
    def test_ticket_commit_failure(self):
        with patch.object(self.db, "commit", side_effect=db_down):
            result = create_ticket(self.alice_ctx, "103", "Broken")
        self.assertEqual(result["error_code"], "database_error")
        self.assertEqual(self.stored_tickets(), [])


class TestRegistry(DatabaseTestCase):
    # 14. Unknown tool names are rejected
    def test_unknown_tool(self):
        result = execute_tool("delete_all_orders", {"order_id": "102"}, self.alice_ctx)
        self.assertFalse(result["success"])
        self.assertIn("Unknown tool", result["error"])

    # 15. Missing, unexpected and wrongly typed arguments are rejected
    def test_invalid_arguments(self):
        cases = {
            "missing": ("get_order_status", {}),
            "unexpected": ("get_order_status", {"order_id": "102", "admin": True}),
            "not a dict": ("get_order_status", ["102"]),
            "missing issue": ("create_ticket", {"order_id": "103"}),
            "bad order id": ("get_order_status", {"order_id": "DROP TABLE"}),
        }
        for name, (tool, args) in cases.items():
            with self.subTest(name):
                self.assertFalse(execute_tool(tool, args, self.alice_ctx)["success"])

    # 16. The LLM cannot choose the user: a user_id argument is rejected
    def test_llm_cannot_pass_user_id(self):
        result = execute_tool("get_order_status", {"order_id": "201", "user_id": self.bob.id}, self.alice_ctx)
        self.assertFalse(result["success"])
        self.assertIn("Unexpected argument", result["error"])

    # 17. The registry runs a valid tool call for the user in the context
    def test_valid_call(self):
        self.assertEqual(execute_tool("get_order_status", {"order_id": "102"}, self.alice_ctx)["status"], "Pending")
        self.assertFalse(execute_tool("get_order_status", {"order_id": "102"}, self.bob_ctx)["success"])

    # 18. cancel_order can never be run directly through the registry
    def test_registry_refuses_cancel(self):
        result = execute_tool("cancel_order", {"order_id": "102"}, self.alice_ctx)
        self.assertFalse(result["success"])
        self.assertEqual(self.stored_order(102).status, "Pending")

    # 19. A crashing tool (e.g. the database is down) returns an error instead of raising
    def test_tool_exception(self):
        with patch.object(self.db, "scalars", side_effect=db_down), patch("builtins.print"):
            result = execute_tool("get_order_status", {"order_id": "102"}, self.alice_ctx)
        self.assertEqual(result["error_code"], "tool_error")
        self.assertNotIn("gone away", result["error"])


if __name__ == "__main__":
    unittest.main()
