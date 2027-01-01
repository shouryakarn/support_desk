"""Add the sales_leads table (Day 6: Sales Agent lead management).

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-28
"""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade():
    # 1. One row per simulated sales follow-up request, owned by the customer who asked
    op.create_table(
        "sales_leads",
        sa.Column("id", sa.String(16), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("product", sa.String(200), nullable=False),
        sa.Column("quantity", sa.Integer(), nullable=True),
        sa.Column("requirements", sa.String(500), nullable=True),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("created_at", sa.DateTime(), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.CheckConstraint("status IN ('New', 'In Progress', 'Closed')", name="ck_sales_leads_status"),
        sa.CheckConstraint("quantity IS NULL OR quantity > 0", name="ck_sales_leads_quantity"),
    )
    op.create_index("ix_sales_leads_user_id", "sales_leads", ["user_id"])


def downgrade():
    # 2. Undo in reverse order
    op.drop_index("ix_sales_leads_user_id", table_name="sales_leads")
    op.drop_table("sales_leads")
