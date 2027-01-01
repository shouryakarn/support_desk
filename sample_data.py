"""SupportDesk AI - Demo customers, sample orders and refunds (seed data).

Orders, refunds and users live in MySQL. This file only DESCRIBES the demo data;
seed.py writes it to the database (without creating duplicates).

These are DEMO accounts for local testing only. The passwords are public on purpose:
never use them, or this seed script, on a real system. All payments are SIMULATED.
"""

from datetime import date, datetime
from decimal import Decimal

# 1. Demo customers. Order numbers are globally unique, so each order has exactly one owner.
DEMO_USERS = [
    {"email": "alice@example.com", "full_name": "Alice Johnson", "password": "AlicePass123!"},
    {"email": "bob@example.com", "full_name": "Bob Smith", "password": "BobPass123!"},
]


def demo_order(order_id, owner, item, status, delivery, amount, method, payment_status):
    """2. One demo order as a dict (amount as Decimal, so money is never a float)."""
    return {"id": order_id, "owner": owner, "item": item, "status": status, "estimated_delivery": delivery,
            "amount": Decimal(amount), "payment_method": method, "payment_status": payment_status}


ALICE, BOB = "alice@example.com", "bob@example.com"

# 3. Demo orders. Every order, payment and refund situation the agent must handle appears:
#    Pending+Paid (cancel -> refund), Pending+Unpaid (cancel -> no refund), Shipped, Delivered,
#    Cancelled with a completed refund, and Cancelled with a refund still being processed.
#    Payment methods match the FAQ (cards, PayPal, Apple Pay, Google Pay; no cash on delivery).
DEMO_ORDERS = [
    demo_order(101, ALICE, "Wireless Mouse", "Shipped", date(2026, 12, 29), "29.99", "Visa", "Paid"),
    demo_order(102, ALICE, "USB-C Charger", "Pending", date(2027, 1, 3), "24.99", "Mastercard", "Paid"),
    demo_order(103, ALICE, "Mechanical Keyboard", "Delivered", date(2026, 12, 20), "89.00", "PayPal", "Paid"),
    demo_order(104, ALICE, "Laptop Stand", "Cancelled", None, "39.50", "Visa", "Refunded"),
    demo_order(105, ALICE, "Noise-Cancelling Headphones", "Pending", date(2027, 1, 5), "149.99", "Apple Pay", "Paid"),
    demo_order(106, ALICE, "Phone Case", "Pending", date(2027, 1, 6), "14.99", "PayPal", "Unpaid"),
    demo_order(201, BOB, "Portable SSD 1TB", "Shipped", date(2026, 12, 30), "79.99", "American Express", "Paid"),
    demo_order(202, BOB, "HD Webcam", "Pending", date(2027, 1, 4), "59.99", "Google Pay", "Paid"),
    demo_order(203, BOB, "Bluetooth Speaker", "Delivered", date(2026, 12, 18), "45.00", "Visa", "Paid"),
    demo_order(204, BOB, "Gaming Headset", "Cancelled", None, "69.99", "Mastercard", "Refund Pending"),
]

# 4. Demo refunds for the two already-cancelled, paid orders (amount and method come from the order)
DEMO_REFUNDS = [
    {"id": "RFD-DEMO0104", "order_id": 104, "status": "Completed", "reason": "Order cancelled by customer",
     "completed_at": datetime(2026, 12, 22, 10, 30)},
    {"id": "RFD-DEMO0204", "order_id": 204, "status": "Processing", "reason": "Order cancelled by customer",
     "completed_at": None},
]
