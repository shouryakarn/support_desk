"""SupportDesk AI - Idempotent seed script: demo customers, their sample orders and refunds.

    python seed.py            Create missing demo users, orders and refunds (safe to run many times)
    python seed.py --reset    Also put the demo orders and refunds back to their original state
                              (e.g. after testing cancellations; removes refunds you created on them)
                              and remove the demo customers' sales leads

"Idempotent" means running it twice changes nothing the second time: users, orders and
refunds are found by email / order number / refund ID and never inserted again.
Run the Alembic migrations first (alembic upgrade head) so the tables exist.
"""

import sys

from sqlalchemy import select

from app import config
from app.models import Order, Refund, SalesLead, User
from app.security import hash_password
from sample_data import DEMO_ORDERS, DEMO_REFUNDS, DEMO_USERS


def seed_database(db, reset=False):
    """1. Insert missing demo data in ONE transaction. Returns counts of what changed."""
    stats = {"users_created": 0, "orders_created": 0, "orders_reset": 0, "orders_skipped": 0,
             "refunds_created": 0, "refunds_removed": 0, "leads_removed": 0}
    try:
        # 1a. Users: look up by email, create only if missing (an existing password is kept)
        users = {}
        for demo in DEMO_USERS:
            user = db.scalars(select(User).where(User.email == demo["email"])).first()
            if user is None:
                user = User(email=demo["email"], full_name=demo["full_name"],
                            hashed_password=hash_password(demo["password"]))
                db.add(user)
                db.flush()  # assigns user.id without committing yet
                stats["users_created"] += 1
            users[demo["email"]] = user

        # 1b. Orders: look up by order number, create only if missing
        seeded_orders = {}
        for demo in DEMO_ORDERS:
            owner = users[demo["owner"]]
            order = db.get(Order, demo["id"])
            if order is None:
                order = Order(id=demo["id"], user_id=owner.id, item=demo["item"], status=demo["status"],
                              estimated_delivery=demo["estimated_delivery"], amount=demo["amount"],
                              payment_method=demo["payment_method"], payment_status=demo["payment_status"])
                db.add(order)
                stats["orders_created"] += 1
            elif order.user_id != owner.id:
                # 1c. Never take over an order number that belongs to someone else
                stats["orders_skipped"] += 1
                continue
            else:
                # 1d. Fixed facts of a demo order (also fills the placeholders of migration 0002)
                order.amount, order.payment_method = demo["amount"], demo["payment_method"]
                if reset and (order.status, order.payment_status) != (demo["status"], demo["payment_status"]):
                    order.status, order.payment_status = demo["status"], demo["payment_status"]
                    stats["orders_reset"] += 1
            seeded_orders[demo["id"]] = order
        db.flush()

        # 1e. --reset: remove refunds that were created on demo orders while testing
        demo_refund_ids = {demo["id"] for demo in DEMO_REFUNDS}
        if reset:
            for refund in db.scalars(select(Refund).where(Refund.order_id.in_(seeded_orders))):
                if refund.id not in demo_refund_ids:
                    db.delete(refund)
                    stats["refunds_removed"] += 1
            db.flush()

        # 1f. --reset: remove the sales leads the demo customers created while testing
        if reset:
            demo_user_ids = [user.id for user in users.values()]
            for lead in db.scalars(select(SalesLead).where(SalesLead.user_id.in_(demo_user_ids))):
                db.delete(lead)
                stats["leads_removed"] += 1
            db.flush()

        # 1g. Demo refunds: create if missing (amount and method copied from the order);
        #     with --reset, an existing demo refund gets its original status back
        for demo in DEMO_REFUNDS:
            order = seeded_orders.get(demo["order_id"])
            if order is None:
                continue
            existing = db.scalars(select(Refund).where(Refund.order_id == order.id)).first()
            if existing is not None:
                if reset and existing.id == demo["id"]:
                    existing.status, existing.completed_at = demo["status"], demo["completed_at"]
                continue
            db.add(Refund(id=demo["id"], order_id=order.id, amount=order.amount, payment_method=order.payment_method,
                          status=demo["status"], reason=demo["reason"], completed_at=demo["completed_at"]))
            stats["refunds_created"] += 1

        # 1h. Commit everything together, or nothing at all
        db.commit()
    except Exception:
        db.rollback()
        raise
    return stats


def main():
    """2. Command line entry point: seed the database named in DATABASE_URL."""
    config.require_database_url()
    from app.database import SessionLocal

    with SessionLocal() as db:
        stats = seed_database(db, reset="--reset" in sys.argv[1:])
    print(
        f"Seed complete: {stats['users_created']} users created, {stats['orders_created']} orders created, "
        f"{stats['orders_reset']} orders reset, {stats['orders_skipped']} skipped (owned by another user), "
        f"{stats['refunds_created']} refunds created, {stats['refunds_removed']} test refunds removed, "
        f"{stats['leads_removed']} test sales leads removed."
    )
    print("Demo logins: " + ", ".join(f"{u['email']} / {u['password']}" for u in DEMO_USERS))


if __name__ == "__main__":
    main()
