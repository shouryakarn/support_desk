"""Add simulated payment details to orders, and the refunds table.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-27
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade():
    # 1. New payment columns on orders. Rows that already exist get temporary defaults
    #    (amount 0.00, method "Unknown", status "Paid"); `python seed.py` then fills in the
    #    real values for the demo orders. batch_alter_table also works on SQLite (tests).
    with op.batch_alter_table("orders") as batch:
        batch.add_column(sa.Column("amount", sa.Numeric(10, 2), nullable=False, server_default="0.00"))
        batch.add_column(sa.Column("payment_method", sa.String(30), nullable=False, server_default="Unknown"))
        batch.add_column(sa.Column("payment_status", sa.String(20), nullable=False, server_default="Paid"))
        batch.create_check_constraint(
            "ck_orders_payment_status", "payment_status IN ('Paid', 'Unpaid', 'Refund Pending', 'Refunded')"
        )
        batch.create_check_constraint("ck_orders_amount", "amount >= 0")

    # 2. Remove the temporary defaults again: new orders must always state these values
    with op.batch_alter_table("orders") as batch:
        batch.alter_column("amount", server_default=None)
        batch.alter_column("payment_method", server_default=None)
        batch.alter_column("payment_status", server_default=None)

    # 3. refunds: at most one refund per order (unique order_id), owned through the order
    op.create_table(
        "refunds",
        sa.Column("id", sa.String(12), primary_key=True),
        sa.Column("order_id", sa.Integer(), sa.ForeignKey("orders.id", ondelete="CASCADE"), nullable=False),
        sa.Column("amount", sa.Numeric(10, 2), nullable=False),
        sa.Column("payment_method", sa.String(30), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("reason", sa.String(200), nullable=False),
        sa.Column("created_at", sa.DateTime(), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.Column("completed_at", sa.DateTime(), nullable=True),
        sa.UniqueConstraint("order_id", name="uq_refunds_order_id"),
        sa.CheckConstraint("status IN ('Initiated', 'Processing', 'Completed')", name="ck_refunds_status"),
        sa.CheckConstraint("amount >= 0", name="ck_refunds_amount"),
    )


def downgrade():
    # 4. Undo in reverse order
    op.drop_table("refunds")
    with op.batch_alter_table("orders") as batch:
        batch.drop_constraint("ck_orders_amount", type_="check")
        batch.drop_constraint("ck_orders_payment_status", type_="check")
        batch.drop_column("payment_status")
        batch.drop_column("payment_method")
        batch.drop_column("amount")
