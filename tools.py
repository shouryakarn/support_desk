"""SupportDesk AI - Agent tools: the Python functions the LLM can ask to run.

The LLM never runs code itself. It only returns a tool NAME and ARGUMENTS; this file
validates them (15), checks ownership (3c) and runs the real function (16).

Every tool returns a plain dictionary:
- {"success": True, ...}                                   when the action worked
- {"success": False, "error": "...", "error_code": "..."}  when it did not

These results are the ONLY source of truth for order data, refunds, leads and policies.

Security: every tool receives a ToolContext (2) built by the BACKEND from the authenticated
login (database session + user ID + chat session). The LLM only supplies order_id / issue /
query / product..., so it can never choose whose data is used.

Payments, refunds and sales leads are SIMULATED: a refund or a lead is a database record;
no money is moved and nobody is notified.
"""

import re
import uuid
from dataclasses import dataclass
from typing import Annotated

from langchain_core.tools import InjectedToolArg, StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ConfigDict, Field, SkipValidation, ValidationError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

import rag
from app.models import CURRENCY, Order, Refund, SalesLead, Ticket

# 1. Limits and fixed texts used by the tools
MAX_ORDER_ID_DIGITS = 9  # fits a MySQL INT column
MAX_ISSUE_LENGTH = 500
MAX_PRODUCT_LENGTH = 200
MAX_REQUIREMENTS_LENGTH = 500
MAX_LEAD_QUANTITY = 1_000_000
MAX_LEADS_LISTED = 5
LEAD_ID_PATTERN = re.compile(r"^LEAD-[0-9A-F]{8}$")
OPEN_LEAD_STATUSES = ("New", "In Progress")
LEAD_NOTE = "This is a simulated sales follow-up request. No sales representative has been notified."

# 1a. What each refund status means. "Initiated" and "Processing" are NOT money returned yet.
REFUND_STATUS_MEANINGS = {
    "Initiated": "The refund has been requested from the payment provider. The money has NOT been returned yet.",
    "Processing": "The payment provider is processing the refund. The money has NOT reached the customer yet.",
    "Completed": "The payment provider has confirmed the refund to the original payment method.",
}


# 2. Who is asking, and which database session to use. Built by the API (app/dependencies.py)
#    or the CLI from the authenticated login: never from arguments written by the LLM.
@dataclass
class ToolContext:
    db: Session
    user_id: int
    session_id: str = "cli"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def error_result(error_code, message, **extra):
    """3a. Build a failure result. error_code lets the API pick the HTTP status (app/dependencies.py)."""
    return {"success": False, "error_code": error_code, "error": message, **extra}


def normalize_order_id(order_id):
    """3b. Turn input such as 102, "102" or "#102" into "102", or return None if invalid."""
    if isinstance(order_id, bool) or not isinstance(order_id, (str, int)):
        return None
    text = str(order_id).strip().lstrip("#").strip()
    if not text.isdigit() or len(text) > MAX_ORDER_ID_DIGITS:
        return None
    return str(int(text))


def find_order(ctx, order_id, lock=False):
    """3c. OWNERSHIP CHECK used by every order tool.

    Returns (order_id, order, None) only if the order belongs to ctx.user_id,
    otherwise (None, None, error_result). Another customer's order gets the SAME
    "not found" message as a missing order, so the tools never reveal that it exists.
    lock=True adds SELECT ... FOR UPDATE, so two requests cannot change the row at once.
    """
    clean_id = normalize_order_id(order_id)
    if clean_id is None:
        return None, None, error_result(
            "invalid_input", f"Invalid order ID {order_id!r}. An order ID contains digits only, for example 102."
        )
    query = select(Order).where(Order.id == int(clean_id), Order.user_id == ctx.user_id)
    if lock:
        query = query.with_for_update()
    order = ctx.db.scalars(query.execution_options(populate_existing=True)).first()
    if order is None:
        return None, None, error_result("not_found", f"Order #{clean_id} was not found in your account.")
    return clean_id, order, None


def money(amount):
    """3d. Decimal("24.9") -> "24.90" (text, so it is JSON-friendly and never rounded wrongly)."""
    return f"{amount:.2f}"


def order_summary(order):
    """3e. The order fields shared by tool results and API responses (JSON-friendly)."""
    return {
        "order_id": str(order.id),
        "item": order.item,
        "status": order.status,
        "estimated_delivery": order.estimated_delivery.isoformat() if order.estimated_delivery else None,
        "amount": money(order.amount),
        "currency": CURRENCY,
        "payment_method": order.payment_method,
        "payment_status": order.payment_status,
    }


def refund_summary(refund):
    """3f. The refund fields shared by tool results and API responses, with what the status means."""
    return {
        "refund_id": refund.id,
        "order_id": str(refund.order_id),
        "amount": money(refund.amount),
        "currency": CURRENCY,
        "payment_method": refund.payment_method,
        "status": refund.status,
        "status_meaning": REFUND_STATUS_MEANINGS[refund.status],
        "money_returned": refund.status == "Completed",
        "initiated_at": refund.created_at.isoformat() if refund.created_at else None,
        "completed_at": refund.completed_at.isoformat() if refund.completed_at else None,
    }


def commit_or_error(ctx, action):
    """3g. Commit the transaction. On failure, roll back and return an error result (else None).

    Success is only ever reported AFTER the commit worked, so the customer is never
    told something happened that was not actually saved.
    """
    try:
        ctx.db.commit()
        return None
    except SQLAlchemyError:
        ctx.db.rollback()
        return error_result("database_error", f"Sorry, the {action} could not be saved. Please try again later.")


def new_id(prefix, model, ctx):
    """3h. A short, unique, human-friendly ID such as TKT-3F9A1C2B, RFD-1A2B3C4D or LEAD-0A1B2C3D."""
    while True:
        candidate = f"{prefix}-{uuid.uuid4().hex[:8].upper()}"
        if ctx.db.get(model, candidate) is None:
            return candidate


# ---------------------------------------------------------------------------
# Operations Agent tools (MySQL: orders, refunds, tickets)
# ---------------------------------------------------------------------------


def get_order_status(ctx, order_id):
    """4. TOOL: status, item, delivery date and payment details of one of the user's orders."""
    _clean_id, order, error = find_order(ctx, order_id)
    if error:
        return error
    return {"success": True, **order_summary(order)}


def check_cancellation_eligibility(ctx, order_id):
    """5. TOOL: can the user's order be cancelled (only Pending orders can), and would a refund follow?"""
    clean_id, order, error = find_order(ctx, order_id)
    if error:
        return error
    status = order.status
    if status == "Pending":
        reason = "The order has not shipped yet, so it can be cancelled."
    elif status == "Cancelled":
        reason = "The order is already cancelled."
    else:
        reason = f"The order is already {status.lower()}, so it can no longer be cancelled."
    eligible = status == "Pending"
    return {
        "success": True, "order_id": clean_id, "status": status, "eligible": eligible, "reason": reason,
        "payment_status": order.payment_status,
        # 5a. A refund is only initiated for orders that were actually paid
        "refund_on_cancel": eligible and order.payment_status == "Paid",
        "refund_amount": money(order.amount) if eligible and order.payment_status == "Paid" else None,
    }


def cancel_order(ctx, order_id):
    """6. TOOL (approval required): cancel a Pending order and, if it was paid, initiate a simulated refund.

    The chat reaches this function ONLY through approval.execute_approved_cancellation (after
    the customer said yes). The cancellation and the refund are saved in ONE transaction.
    """
    # 6a. Lock the row, re-check ownership and status at the moment of the change
    clean_id, order, error = find_order(ctx, order_id, lock=True)
    if error:
        return error
    if order.status != "Pending":
        ctx.db.rollback()  # release the row lock
        return error_result(
            "not_eligible", f"Order #{clean_id} cannot be cancelled because its status is {order.status}.",
            order_id=clean_id,
        )

    # 6b. Cancel the order
    order.status = "Cancelled"

    # 6c. Paid order: initiate a SIMULATED refund of the full amount to the original payment
    #     method. Never twice: an existing refund is kept (refunds.order_id is also UNIQUE).
    refund = None
    if order.payment_status == "Paid":
        existing = ctx.db.scalars(select(Refund).where(Refund.order_id == order.id)).first()
        if existing is None:
            refund = Refund(id=new_id("RFD", Refund, ctx), order_id=order.id, amount=order.amount,
                            payment_method=order.payment_method, status="Initiated",
                            reason="Order cancelled by customer")
            ctx.db.add(refund)
            order.payment_status = "Refund Pending"

    # 6d. Commit both changes together; report success only after the commit worked
    error = commit_or_error(ctx, "cancellation")
    if error:
        return error
    result = {"success": True, "order_id": clean_id, "status": "Cancelled", "payment_status": order.payment_status,
              "message": f"Order #{clean_id} has been cancelled."}
    if refund is not None:
        ctx.db.refresh(refund)  # load created_at from the database
        result["refund"] = refund_summary(refund)
    elif order.payment_status == "Unpaid":
        result["refund"] = None
        result["refund_note"] = "No refund is needed because no payment was taken for this order."
    return result


def create_ticket(ctx, order_id, issue):
    """7. TOOL: open a support ticket for one of the user's orders (also used to escalate to a human)."""
    # 7a. Ownership check, then validate the issue text the LLM wrote
    clean_id, order, error = find_order(ctx, order_id)
    if error:
        return error
    if not isinstance(issue, str) or not issue.strip():
        return error_result("invalid_input", "Please describe the issue so a ticket can be created.")
    if len(issue) > MAX_ISSUE_LENGTH:
        return error_result("invalid_input", f"The issue description must be at most {MAX_ISSUE_LENGTH} characters.")

    # 7b. Insert with a unique ticket ID, then commit; report the ID only after the commit worked
    ticket_id = new_id("TKT", Ticket, ctx)
    ctx.db.add(Ticket(id=ticket_id, user_id=ctx.user_id, order_id=order.id, issue=issue.strip(), status="Open"))
    error = commit_or_error(ctx, "ticket")
    if error:
        return error
    return {"success": True, "ticket_id": ticket_id, "order_id": clean_id, "status": "Open"}


def get_refund_status(ctx, order_id):
    """8. TOOL: the refund of one of the user's orders, or a note that the order has no refund."""
    clean_id, order, error = find_order(ctx, order_id)  # ownership check first
    if error:
        return error
    refund = ctx.db.scalars(select(Refund).where(Refund.order_id == order.id)).first()
    if refund is None:
        return {"success": True, "order_id": clean_id, "refund_found": False,
                "order_status": order.status, "payment_status": order.payment_status,
                "message": f"There is no refund for order #{clean_id}."}
    return {"success": True, "refund_found": True, **refund_summary(refund)}


# ---------------------------------------------------------------------------
# Knowledge Agent tool (ChromaDB, see rag.py)
# ---------------------------------------------------------------------------


def search_knowledge_base_tool(ctx, query):
    """9. TOOL: search the company documents (rag.py 11). Needs no user data; ctx keeps the shape equal."""
    return rag.search_knowledge_base(query)


# ---------------------------------------------------------------------------
# Sales Agent tools (MySQL: sales_leads)
# ---------------------------------------------------------------------------


def lead_summary(lead):
    """10. The lead fields shared by tool results and API responses (JSON-friendly)."""
    return {
        "lead_id": lead.id,
        "product": lead.product,
        "quantity": lead.quantity,
        "requirements": lead.requirements,
        "status": lead.status,
        "created_at": lead.created_at.isoformat() if lead.created_at else None,
    }


def create_sales_lead(ctx, product, quantity=None, requirements=None):
    """11. TOOL: record a New sales follow-up request owned by ctx.user_id.

    The LLM never chooses the owner or the status. Without a product the tool refuses,
    so the agent has to ask the customer instead of inventing one.
    """
    # 11a. Validate the details the LLM collected from the customer
    product = product.strip() if isinstance(product, str) else ""
    if not product:
        return error_result("missing_information",
                            "Ask the customer which product or purchase requirement the inquiry is about.")
    if len(product) > MAX_PRODUCT_LENGTH:
        return error_result("invalid_input", f"The product description must be at most {MAX_PRODUCT_LENGTH} characters.")
    if quantity is not None and (isinstance(quantity, bool) or not isinstance(quantity, int)
                                 or not 0 < quantity <= MAX_LEAD_QUANTITY):
        return error_result("invalid_input", f"The quantity must be a whole number from 1 to {MAX_LEAD_QUANTITY}.")
    requirements = requirements.strip() if isinstance(requirements, str) and requirements.strip() else None
    if requirements and len(requirements) > MAX_REQUIREMENTS_LENGTH:
        return error_result("invalid_input", f"The requirements must be at most {MAX_REQUIREMENTS_LENGTH} characters.")

    # 11b. No duplicate business records: an open lead for the same product is returned instead
    existing = ctx.db.scalars(
        select(SalesLead).where(SalesLead.user_id == ctx.user_id, SalesLead.status.in_(OPEN_LEAD_STATUSES),
                                SalesLead.product == product)
    ).first()
    if existing is not None:
        return {"success": True, "already_exists": True, **lead_summary(existing), "note": LEAD_NOTE,
                "message": f"The customer already has an open sales lead for this request ({existing.id})."}

    # 11c. Insert with status New, commit, and report the ID only after the commit worked
    lead_id = new_id("LEAD", SalesLead, ctx)
    ctx.db.add(SalesLead(id=lead_id, user_id=ctx.user_id, product=product, quantity=quantity,
                         requirements=requirements, status="New"))
    error = commit_or_error(ctx, "sales lead")
    if error:
        return error
    lead = ctx.db.get(SalesLead, lead_id)
    ctx.db.refresh(lead)  # load created_at from the database
    return {"success": True, "already_exists": False, **lead_summary(lead), "note": LEAD_NOTE}


def get_lead_status(ctx, lead_id=None):
    """12. TOOL: one of the customer's leads, or (without lead_id) their most recent leads.

    Another customer's lead gets the same "not found" answer as a missing one.
    """
    # 12a. No lead ID -> list this customer's latest leads
    if lead_id is None or (isinstance(lead_id, str) and not lead_id.strip()):
        leads = ctx.db.scalars(select(SalesLead).where(SalesLead.user_id == ctx.user_id)
                               .order_by(SalesLead.created_at.desc(), SalesLead.id.desc()).limit(MAX_LEADS_LISTED))
        summaries = [lead_summary(lead) for lead in leads]
        return {"success": True, "leads": summaries, "count": len(summaries),
                "message": None if summaries else "The customer has no sales inquiries yet."}

    # 12b. One lead: validate the ID format, then look it up WITH the ownership filter
    clean_id = lead_id.strip().upper() if isinstance(lead_id, str) else ""
    if not LEAD_ID_PATTERN.match(clean_id):
        return error_result("invalid_input", f"Invalid lead ID {lead_id!r}. A lead ID looks like LEAD-3F9A1C2B.")
    lead = ctx.db.scalars(
        select(SalesLead).where(SalesLead.id == clean_id, SalesLead.user_id == ctx.user_id)
        .execution_options(populate_existing=True)
    ).first()
    if lead is None:
        return error_result("not_found", f"Sales lead {clean_id} was not found in your account.")
    return {"success": True, **lead_summary(lead), "note": LEAD_NOTE}


# ---------------------------------------------------------------------------
# Tool argument schemas, registry and LangChain tool definitions
# ---------------------------------------------------------------------------


# 13. Argument schemas (Pydantic). The LLM receives these as the tool definitions.
#     "ctx" is an InjectedToolArg: LangChain hides it from the LLM, and only OUR code fills it
#     in (execute_tool, 16). coerce_numbers_to_str turns an order ID sent as 102 into "102".
class ToolArgs(BaseModel):
    model_config = ConfigDict(coerce_numbers_to_str=True, arbitrary_types_allowed=True)
    ctx: Annotated[ToolContext, InjectedToolArg, SkipValidation]


class OrderArgs(ToolArgs):
    order_id: str = Field(description='The numeric order ID, for example "102".')


class TicketArgs(OrderArgs):
    issue: str = Field(description="A short description of the customer's problem.")


class KnowledgeArgs(ToolArgs):
    query: str = Field(description='A clear, self-contained search question, e.g. "How long do refunds take?"')


class LeadArgs(ToolArgs):
    product: str = Field(description="The product or purchase requirement, in the customer's own words.")
    quantity: int | None = Field(default=None, description="Number of units, ONLY if the customer stated it.")
    requirements: str | None = Field(
        default=None, description="Other requirements the customer stated (budget, deadline, delivery...), if any."
    )


class LeadStatusArgs(ToolArgs):
    lead_id: str | None = Field(
        default=None, description='A lead ID such as "LEAD-3F9A1C2B". Leave it out to list the customer\'s leads.'
    )


# 14. The tool registry: the ONLY functions the agents may run. Looking a name up here
#     (never eval() or getattr) means the LLM can never run arbitrary code: an unknown name is
#     rejected. "user_id" is not an argument anywhere, so the LLM cannot ask for another user's data.
#     Which AGENT may use which tool is decided in specialists.py.
TOOL_REGISTRY = {
    "get_order_status": {
        "function": get_order_status, "args_schema": OrderArgs,
        "description": (
            "Look up one of the signed-in customer's orders: status, item, estimated delivery date, "
            "amount, payment method and payment status. Use it for payment questions about an order too."
        ),
    },
    "check_cancellation_eligibility": {
        "function": check_cancellation_eligibility, "args_schema": OrderArgs,
        "description": (
            "Check whether an order can be cancelled (only Pending orders can), and whether cancelling "
            "it would initiate a refund (only for paid orders)."
        ),
    },
    "cancel_order": {
        "function": cancel_order, "args_schema": OrderArgs,
        "description": (
            "Request cancellation of an order. The system then asks the customer for explicit "
            "confirmation itself; the order is NOT cancelled until the customer approves. Call this as "
            "soon as the customer wants to cancel an eligible order, instead of asking them to confirm "
            "in your own words. For a paid order, a refund is initiated automatically after the cancellation."
        ),
    },
    "create_ticket": {
        "function": create_ticket, "args_schema": TicketArgs,
        "description": (
            "Create a support ticket for a problem with an order, such as a damaged or missing item, "
            "or to escalate to a human support agent."
        ),
    },
    "get_refund_status": {
        "function": get_refund_status, "args_schema": OrderArgs,
        "description": (
            "Get the refund of one of the signed-in customer's orders: refund ID, amount, payment method "
            "and status (Initiated, Processing or Completed). Only Completed means the money was returned."
        ),
    },
    "search_knowledge_base": {
        "function": search_knowledge_base_tool, "args_schema": KnowledgeArgs,
        "description": (
            "Search SupportDesk Store's official company documents (refund, return, shipping and "
            "warranty policies, and FAQs). Returns the most relevant passages with their sources. "
            "Use it for any question about company policies, fees, timelines, payment methods or "
            "procedures. It does not contain data about individual orders."
        ),
    },
    "create_sales_lead": {
        "function": create_sales_lead, "args_schema": LeadArgs,
        "description": (
            "Record a sales follow-up request (a lead) for a sales or bulk purchase inquiry of the signed-in "
            "customer. Only call it when the customer asks for or agrees to a sales follow-up, and only with "
            "details the customer actually gave. Returns the lead ID; the lead starts with status New."
        ),
    },
    "get_lead_status": {
        "function": get_lead_status, "args_schema": LeadStatusArgs,
        "description": (
            "Look up one of the signed-in customer's sales leads by lead ID (status New, In Progress or "
            "Closed), or list their most recent leads when no lead ID is given."
        ),
    },
}

# 14a. Tools with side effects that must never run without explicit customer approval (approval.py)
APPROVAL_REQUIRED_TOOLS = {"cancel_order"}

# 14b. The same functions wrapped as LangChain tools (execute_tool, 16, runs them)
LANGCHAIN_TOOLS = [
    StructuredTool.from_function(
        func=entry["function"], name=name, description=entry["description"], args_schema=entry["args_schema"]
    )
    for name, entry in TOOL_REGISTRY.items()
]
TOOLS_BY_NAME = {tool.name: tool for tool in LANGCHAIN_TOOLS}

# 14c. The tool DEFINITIONS sent to the LLM (name, description, JSON schema of the arguments).
#      convert_to_openai_tool is LangChain's standard format and leaves out injected arguments,
#      so "ctx" is never shown to the LLM. specialists.py picks each agent's own definitions by name.
TOOL_DEFINITIONS = [convert_to_openai_tool(tool) for tool in LANGCHAIN_TOOLS]
TOOL_DEFINITIONS_BY_NAME = {definition["function"]["name"]: definition for definition in TOOL_DEFINITIONS}


# ---------------------------------------------------------------------------
# Validating and executing a tool call written by the LLM
# ---------------------------------------------------------------------------


def validate_tool_call(name, args):
    """15. Check the tool name and argument names the LLM sent. Return an error result, or None if valid."""
    if name not in TOOL_REGISTRY:
        return error_result("invalid_input", f"Unknown tool {name!r}.")
    if not isinstance(args, dict):
        return error_result("invalid_input", f"Arguments for {name} must be an object.")

    # 15a. Allowed and required arguments come from the tool's schema ("ctx" is never allowed)
    fields = TOOL_REGISTRY[name]["args_schema"].model_fields
    allowed = [param for param in fields if param != "ctx"]
    missing = [param for param in allowed if fields[param].is_required() and param not in args]
    unexpected = [param for param in args if param not in allowed]
    if missing:
        return error_result("invalid_input", f"Missing argument(s) for {name}: {', '.join(missing)}.")
    if unexpected:
        return error_result("invalid_input", f"Unexpected argument(s) for {name}: {', '.join(unexpected)}.")
    return None


def execute_tool(name, args, ctx):
    """16. Validate, then run a registered tool for the authenticated user in ctx.

    Receives: the tool name + arguments written by the LLM, and the trusted ToolContext.
    Returns:  the tool's result dictionary (never raises).
    Tools in APPROVAL_REQUIRED_TOOLS are refused here: only the approval workflow may run them.
    """
    # 16a. Reject unknown tools, bad argument names and approval-gated tools
    error = validate_tool_call(name, args)
    if error:
        return error
    if name in APPROVAL_REQUIRED_TOOLS:
        return error_result("approval_required", f"{name} requires explicit customer approval.")

    try:
        # 16b. ctx is added by the backend AFTER validation; Pydantic then checks the value types
        return TOOLS_BY_NAME[name].invoke({**args, "ctx": ctx})
    except ValidationError as error:
        fields = ", ".join(str(item["loc"][0]) for item in error.errors() if item.get("loc"))
        return error_result("invalid_input", f"Invalid value for {name}: {fields or 'arguments'}.")
    except Exception as error:  # a bug or database outage inside a tool must not crash the agent
        # 16c. Undo any half-finished database work. The details go to the server log only:
        #      internal error text is never sent to the LLM or shown to the customer.
        ctx.db.rollback()
        print(f"  [tools] {name} failed: {error!r}")
        return error_result("tool_error", f"The {name} tool is temporarily unavailable. Please try again later.")
