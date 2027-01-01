"""SupportDesk AI - API tests: /orders and /tickets, including cross-customer authorization."""

import unittest
from unittest.mock import patch

from sqlalchemy.exc import OperationalError

from tests.test_api_auth import ApiTestCase


def db_down(*_args, **_kwargs):
    raise OperationalError("COMMIT", {}, Exception("MySQL server has gone away"))


class TestOrders(ApiTestCase):
    # 1. A customer lists only their own orders
    def test_list_own_orders(self):
        alice = self.client.get("/orders", headers=self.auth_headers(self.alice)).json()
        bob = self.client.get("/orders", headers=self.auth_headers(self.bob)).json()
        self.assertEqual([o["order_id"] for o in alice], ["101", "102", "103", "104", "105", "106"])
        self.assertEqual([o["order_id"] for o in bob], ["201", "202", "203", "204"])

    # 2. Track an own order
    def test_track_order(self):
        response = self.client.get("/orders/102", headers=self.auth_headers(self.alice))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"order_id": "102", "item": "USB-C Charger", "status": "Pending",
                                           "estimated_delivery": "2027-01-03", "amount": "24.99",
                                           "currency": "USD", "payment_method": "Mastercard",
                                           "payment_status": "Paid"})

    # 3. Another customer's order: 404, exactly like a missing one; invalid ID: 422
    def test_track_foreign_missing_invalid(self):
        headers = self.auth_headers(self.alice)
        self.assertEqual(self.client.get("/orders/201", headers=headers).status_code, 404)
        self.assertEqual(self.client.get("/orders/999", headers=headers).status_code, 404)
        self.assertEqual(self.client.get("/orders/abc", headers=headers).status_code, 422)

    # 4. Cancel an own Pending order: committed to the database
    def test_cancel_own_order(self):
        response = self.client.post("/orders/102/cancel", headers=self.auth_headers(self.alice))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "Cancelled")
        self.assertEqual(self.stored_order(102).status, "Cancelled")

    # 5. Shipped or already cancelled orders: 409 Conflict, unchanged
    def test_cancel_ineligible(self):
        headers = self.auth_headers(self.alice)
        for order_id, status in [(101, "Shipped"), (104, "Cancelled")]:
            with self.subTest(order_id=order_id):
                self.assertEqual(self.client.post(f"/orders/{order_id}/cancel", headers=headers).status_code, 409)
                self.assertEqual(self.stored_order(order_id).status, status)

    # 6. Cancelling another customer's order: 404, and Bob's order is unchanged
    def test_cancel_foreign_order(self):
        response = self.client.post("/orders/202/cancel", headers=self.auth_headers(self.alice))
        self.assertEqual(response.status_code, 404)
        self.assertEqual(self.stored_order(202).status, "Pending")

    # 7. A database failure during the cancellation: 503, nothing changed
    def test_cancel_database_failure(self):
        with patch("sqlalchemy.orm.Session.commit", side_effect=db_down):
            response = self.client.post("/orders/102/cancel", headers=self.auth_headers(self.alice))
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("gone away", response.text)
        self.assertEqual(self.stored_order(102).status, "Pending")


class TestTickets(ApiTestCase):
    def open_ticket(self, user, order_id="103", issue="The keyboard arrived damaged."):
        return self.client.post("/tickets", json={"order_id": order_id, "issue": issue}, headers=self.auth_headers(user))

    # 8. Open a ticket for an own order: 201, stored in the database
    def test_create_ticket(self):
        response = self.open_ticket(self.alice)
        self.assertEqual(response.status_code, 201)
        body = response.json()
        self.assertTrue(body["ticket_id"].startswith("TKT-"))
        self.assertEqual((body["order_id"], body["status"]), ("103", "Open"))
        self.assertEqual([t.id for t in self.stored_tickets(self.alice.id)], [body["ticket_id"]])

    # 9. Tickets can only be opened for own orders, with a valid issue
    def test_create_ticket_rejected(self):
        self.assertEqual(self.open_ticket(self.alice, order_id="203").status_code, 404)  # Bob's order
        self.assertEqual(self.open_ticket(self.alice, order_id="999").status_code, 404)
        self.assertEqual(self.open_ticket(self.alice, issue="").status_code, 422)
        self.assertEqual(self.open_ticket(self.alice, issue="x" * 501).status_code, 422)
        self.assertEqual(self.stored_tickets(), [])

    # 10. Customers list and read only their own tickets
    def test_ticket_isolation(self):
        alice_ticket = self.open_ticket(self.alice).json()["ticket_id"]
        bob_ticket = self.open_ticket(self.bob, order_id="203", issue="No sound.").json()["ticket_id"]

        alice_list = self.client.get("/tickets", headers=self.auth_headers(self.alice)).json()
        self.assertEqual([t["ticket_id"] for t in alice_list], [alice_ticket])

        self.assertEqual(self.client.get(f"/tickets/{alice_ticket}", headers=self.auth_headers(self.alice)).status_code, 200)
        self.assertEqual(self.client.get(f"/tickets/{bob_ticket}", headers=self.auth_headers(self.alice)).status_code, 404)
        self.assertEqual(self.client.get(f"/tickets/{alice_ticket}", headers=self.auth_headers(self.bob)).status_code, 404)

    # 11. A database failure while saving the ticket: 503, no ticket
    def test_ticket_database_failure(self):
        with patch("sqlalchemy.orm.Session.commit", side_effect=db_down):
            self.assertEqual(self.open_ticket(self.alice).status_code, 503)
        self.assertEqual(self.stored_tickets(), [])


if __name__ == "__main__":
    unittest.main()
