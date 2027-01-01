"""SupportDesk AI - Database tests: models, constraints, transactions, seeding and migrations."""

import shutil
import tempfile
import unittest
from pathlib import Path

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy import func, inspect, select
from sqlalchemy.exc import IntegrityError

import seed
from app.database import Base, SessionLocal, get_db, make_engine
from app.models import Order, Ticket, User
from sample_data import DEMO_ORDERS, DEMO_USERS
from tests.helpers import DatabaseTestCase
from tools import create_ticket

PROJECT_DIR = Path(__file__).resolve().parent.parent


class TestModels(DatabaseTestCase):
    # 1. Relationships connect users, orders and tickets
    def test_relationships(self):
        create_ticket(self.alice_ctx, "103", "Broken key")
        with SessionLocal() as db:
            alice = db.get(User, self.alice.id)
            self.assertEqual(sorted(o.id for o in alice.orders), [101, 102, 103, 104, 105, 106])
            self.assertEqual(db.get(Order, 104).refund.id, "RFD-DEMO0104")   # order.refund
            self.assertEqual(db.get(Order, 104).refund.order.user.email, "alice@example.com")
            self.assertIsNone(db.get(Order, 102).refund)
            ticket = alice.tickets[0]
            self.assertEqual(ticket.order.id, 103)
            self.assertEqual(ticket.order.user.email, "alice@example.com")
            self.assertEqual(db.get(Order, 103).tickets[0].id, ticket.id)

    # 2. The database itself rejects bad data (foreign key, check constraint, unique email)
    def test_constraints(self):
        bad_rows = {
            "unknown user": Order(id=900, user_id=9999, item="X", status="Pending"),
            "invalid status": Order(id=901, user_id=self.alice.id, item="X", status="Lost"),
            "duplicate email": User(email="alice@example.com", full_name="Fake", hashed_password="x"),
            "unknown order": Ticket(id="TKT-TEST0001", user_id=self.alice.id, order_id=9999, issue="x", status="Open"),
        }
        for name, row in bad_rows.items():
            with self.subTest(name), SessionLocal() as db:
                db.add(row)
                with self.assertRaises(IntegrityError):
                    db.commit()
                db.rollback()

    # 3. Committed data survives the session (it is really in the database)
    def test_persistence(self):
        with SessionLocal() as db:
            db.get(Order, 105).status = "Shipped"
            db.commit()
        self.assertEqual(self.stored_order(105).status, "Shipped")

    # 4. Deleting a user also deletes their orders and tickets (ON DELETE CASCADE)
    def test_cascade_delete(self):
        create_ticket(self.alice_ctx, "103", "Broken key")
        with SessionLocal() as db:
            db.delete(db.get(User, self.alice.id))
            db.commit()
            self.assertIsNone(db.get(Order, 101))
            self.assertEqual(db.scalar(select(func.count()).select_from(Ticket)), 0)
            self.assertIsNotNone(db.get(Order, 201))  # Bob's data is untouched


class TestTransactions(DatabaseTestCase):
    # 5. get_db rolls back uncommitted work when the request fails, and always closes
    def test_get_db_rolls_back_on_error(self):
        generator = get_db()
        db = next(generator)
        db.get(Order, 102).status = "Cancelled"
        db.flush()  # sent to the database, but not committed
        with self.assertRaises(RuntimeError):
            generator.throw(RuntimeError("the endpoint crashed"))
        self.assertEqual(self.stored_order(102).status, "Pending")

    # 6. A failing seed commits nothing at all (one transaction)
    def test_seed_is_atomic(self):
        Base.metadata.drop_all(self.db.get_bind())
        Base.metadata.create_all(self.db.get_bind())
        broken = DEMO_ORDERS + [{**DEMO_ORDERS[0], "id": 999, "status": "Lost"}]  # violates the check constraint
        original = seed.DEMO_ORDERS
        seed.DEMO_ORDERS = broken
        try:
            with SessionLocal() as db, self.assertRaises(IntegrityError):
                seed.seed_database(db)
        finally:
            seed.DEMO_ORDERS = original
        with SessionLocal() as db:
            self.assertEqual(db.scalar(select(func.count()).select_from(User)), 0)
            self.assertEqual(db.scalar(select(func.count()).select_from(Order)), 0)


class TestSeed(DatabaseTestCase):
    def counts(self):
        with SessionLocal() as db:
            return (db.scalar(select(func.count()).select_from(User)),
                    db.scalar(select(func.count()).select_from(Order)))

    # 7. Seeding again creates nothing new (idempotent); every order has the right owner
    def test_idempotent(self):
        self.assertEqual(self.counts(), (len(DEMO_USERS), len(DEMO_ORDERS)))
        with SessionLocal() as db:
            stats = seed.seed_database(db)
        self.assertEqual((stats["users_created"], stats["orders_created"]), (0, 0))
        self.assertEqual(self.counts(), (len(DEMO_USERS), len(DEMO_ORDERS)))
        with SessionLocal() as db:
            for demo in DEMO_ORDERS:
                self.assertEqual(db.get(Order, demo["id"]).user.email, demo["owner"])

    # 8. Without --reset, changed orders keep their status; with --reset they are restored
    def test_reset(self):
        with SessionLocal() as db:
            db.get(Order, 102).status = "Cancelled"
            db.commit()
            self.assertEqual(seed.seed_database(db)["orders_reset"], 0)
        self.assertEqual(self.stored_order(102).status, "Cancelled")
        with SessionLocal() as db:
            self.assertEqual(seed.seed_database(db, reset=True)["orders_reset"], 1)
        self.assertEqual(self.stored_order(102).status, "Pending")

    # 9. An order number that already belongs to another (real) customer is never taken over
    def test_never_takes_over_orders(self):
        with SessionLocal() as db:
            db.get(Order, 101).user_id = self.bob.id
            db.commit()
            self.assertEqual(seed.seed_database(db, reset=True)["orders_skipped"], 1)
        self.assertEqual(self.stored_order(101).user_id, self.bob.id)


class TestMigrations(unittest.TestCase):
    """10. The Alembic migration builds exactly the tables the models describe."""

    def setUp(self):
        folder = Path(tempfile.mkdtemp(prefix="supportdesk_migration_test_"))
        self.url = f"sqlite:///{(folder / 'migrated.db').as_posix()}"
        self.engine = make_engine(self.url)
        self.addCleanup(shutil.rmtree, folder, True)
        self.addCleanup(self.engine.dispose)
        self.config = Config(str(PROJECT_DIR / "alembic.ini"))
        self.config.attributes["database_url"] = self.url  # a separate, temporary database
        self.config.attributes["configure_logger"] = False

    def test_upgrade_matches_models_and_downgrade(self):
        command.upgrade(self.config, "head")
        with self.engine.connect() as connection:
            differences = compare_metadata(MigrationContext.configure(connection), Base.metadata)
        self.assertEqual(differences, [])
        self.assertTrue({"users", "orders", "tickets"} <= set(inspect(self.engine).get_table_names()))

        command.downgrade(self.config, "base")
        self.assertFalse({"users", "orders", "tickets"} & set(inspect(self.engine).get_table_names()))


if __name__ == "__main__":
    unittest.main()
