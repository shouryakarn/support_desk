"""SupportDesk AI - ORM models: users, orders, tickets, refunds, chat_sessions and sales_leads.

    users 1 ──< orders 1 ──< tickets
      1           1 │
      │             └──── 0..1 refunds   (at most ONE refund per order: unique order_id)
      ├─────────────< tickets            (a ticket also records which user opened it)
      ├─────────────< chat_sessions      (each one points to a LangGraph thread)
      └─────────────< sales_leads        (simulated sales follow-up requests)

Payments are SIMULATED: an order only records its amount, payment method and payment
status. No money is ever moved; a refund row is a record of a requested refund.
Any change here needs a new Alembic migration (see README: "Database migrations").
"""

from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    Numeric,
    String,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

ORDER_STATUSES = ("Pending", "Shipped", "Delivered", "Cancelled")
TICKET_STATUSES = ("Open", "In Progress", "Closed")
# Payment status of an order (simulated): "Refund Pending" = a refund was initiated, not paid out yet
PAYMENT_STATUSES = ("Paid", "Unpaid", "Refund Pending", "Refunded")
# Refund lifecycle: Initiated -> Processing -> Completed (only "Completed" means money was returned)
REFUND_STATUSES = ("Initiated", "Processing", "Completed")
CURRENCY = "USD"
# Sales lead lifecycle. New leads are always "New"; only staff (not customers or the LLM)
# would move them on, so no endpoint or tool changes a lead's status.
LEAD_STATUSES = ("New", "In Progress", "Closed")


class User(Base):
    """1. A customer account. The password is stored only as an Argon2 hash."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(100))
    hashed_password: Mapped[str] = mapped_column(String(255))
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=text("CURRENT_TIMESTAMP"))

    # 1a. Relationships: user.orders and user.tickets
    orders: Mapped[list["Order"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    tickets: Mapped[list["Ticket"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    chat_sessions: Mapped[list["ChatSession"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    sales_leads: Mapped[list["SalesLead"]] = relationship(back_populates="user", cascade="all, delete-orphan")


class Order(Base):
    """2. A customer order. user_id says who owns it: the basis of every ownership check."""

    __tablename__ = "orders"
    __table_args__ = (
        CheckConstraint(f"status IN {ORDER_STATUSES}", name="ck_orders_status"),
        CheckConstraint(f"payment_status IN {PAYMENT_STATUSES}", name="ck_orders_payment_status"),
        CheckConstraint("amount >= 0", name="ck_orders_amount"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)  # The public order number, e.g. 101
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    item: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(20), default="Pending")
    estimated_delivery: Mapped[date | None] = mapped_column(Date, nullable=True)

    # 2a. Simulated payment details (no separate payments table)
    amount: Mapped[Decimal] = mapped_column(Numeric(10, 2))  # total charged, incl. shipping, in USD
    payment_method: Mapped[str] = mapped_column(String(30))  # e.g. "Visa", "PayPal"
    payment_status: Mapped[str] = mapped_column(String(20), default="Paid")

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=text("CURRENT_TIMESTAMP"))
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=text("CURRENT_TIMESTAMP"), onupdate=func.now())

    # 2b. Relationships: order.user, order.tickets and order.refund (None if there is no refund)
    user: Mapped["User"] = relationship(back_populates="orders")
    tickets: Mapped[list["Ticket"]] = relationship(back_populates="order", cascade="all, delete-orphan")
    refund: Mapped["Refund | None"] = relationship(back_populates="order", cascade="all, delete-orphan")


class Ticket(Base):
    """3. A support ticket about one order, e.g. "TKT-3F9A1C2B"."""

    __tablename__ = "tickets"
    __table_args__ = (
        CheckConstraint(f"status IN {TICKET_STATUSES}", name="ck_tickets_status"),
    )

    id: Mapped[str] = mapped_column(String(12), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"), index=True)
    issue: Mapped[str] = mapped_column(String(500))
    status: Mapped[str] = mapped_column(String(20), default="Open")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=text("CURRENT_TIMESTAMP"))

    # 3a. Relationships: ticket.user and ticket.order
    user: Mapped["User"] = relationship(back_populates="tickets")
    order: Mapped["Order"] = relationship(back_populates="tickets")


class Refund(Base):
    """4. A SIMULATED refund for one order, e.g. "RFD-1A2B3C4D".

    The owner is order.user_id (no separate user column). order_id is UNIQUE, so the
    database itself refuses a second refund for the same order.
    """

    __tablename__ = "refunds"
    __table_args__ = (
        UniqueConstraint("order_id", name="uq_refunds_order_id"),
        CheckConstraint(f"status IN {REFUND_STATUSES}", name="ck_refunds_status"),
        CheckConstraint("amount >= 0", name="ck_refunds_amount"),
    )

    id: Mapped[str] = mapped_column(String(12), primary_key=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"))
    amount: Mapped[Decimal] = mapped_column(Numeric(10, 2))
    payment_method: Mapped[str] = mapped_column(String(30))  # refunded to the original method
    status: Mapped[str] = mapped_column(String(20), default="Initiated")
    reason: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=text("CURRENT_TIMESTAMP"))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    # 4a. Relationship: refund.order (and through it, refund.order.user)
    order: Mapped["Order"] = relationship(back_populates="refund")


class ChatSession(Base):
    """5. One chat conversation of a user, linked to its LangGraph thread.

    The messages themselves are NOT here: LangGraph's checkpointer stores them under
    thread_id (memory.py). This table says WHO owns WHICH thread, so a customer can only
    ever reach their own conversations, and it survives a server restart.
    """

    __tablename__ = "chat_sessions"
    __table_args__ = (
        UniqueConstraint("thread_id", name="uq_chat_sessions_thread_id"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)  # public, random session ID
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    thread_id: Mapped[str] = mapped_column(String(64))              # LangGraph thread ID (never shown)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=text("CURRENT_TIMESTAMP"))

    # 5a. Relationship: chat_session.user
    user: Mapped["User"] = relationship(back_populates="chat_sessions")


class SalesLead(Base):
    """6. A SIMULATED sales follow-up request, e.g. "LEAD-3F9A1C2B".

    Created by the Sales Agent (tools.py 11) for the AUTHENTICATED customer. Nobody is
    notified: it is only a record that the sales team could follow up on.
    """

    __tablename__ = "sales_leads"
    __table_args__ = (
        CheckConstraint(f"status IN {LEAD_STATUSES}", name="ck_sales_leads_status"),
        CheckConstraint("quantity IS NULL OR quantity > 0", name="ck_sales_leads_quantity"),
    )

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    product: Mapped[str] = mapped_column(String(200))                        # what the customer wants to buy
    quantity: Mapped[int | None] = mapped_column(Integer, nullable=True)     # if the customer gave one
    requirements: Mapped[str | None] = mapped_column(String(500), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="New")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=text("CURRENT_TIMESTAMP"))

    # 6a. Relationship: sales_lead.user
    user: Mapped["User"] = relationship(back_populates="sales_leads")
