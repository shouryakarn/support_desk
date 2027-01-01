"""SupportDesk AI - /orders endpoints. A customer only ever sees and changes their own orders.

The endpoints reuse the agent's tools (tools.py), so the ownership checks and database
transactions are the same whether a request comes from the API or from the chat agent.
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select

from app.dependencies import get_tool_context, raise_for_tool_error
from app.models import Order
from app.schemas import CancelOut, OrderOut, RefundOut
from tools import (
    ToolContext,
    cancel_order,
    check_cancellation_eligibility,
    get_order_status,
    get_refund_status,
    order_summary,
)

router = APIRouter(prefix="/orders", tags=["Orders"])


@router.get("", response_model=list[OrderOut])
def list_my_orders(ctx: ToolContext = Depends(get_tool_context)):
    """1. All orders of the logged-in customer (filtered by user_id in the SQL query)."""
    orders = ctx.db.scalars(select(Order).where(Order.user_id == ctx.user_id).order_by(Order.id))
    return [order_summary(order) for order in orders]


@router.get("/{order_id}", response_model=OrderOut)
def track_order(order_id: str, ctx: ToolContext = Depends(get_tool_context)):
    """2. Track one order. Another customer's order returns 404, like a missing one."""
    return raise_for_tool_error(get_order_status(ctx, order_id))


@router.post("/{order_id}/cancel", response_model=CancelOut)
def cancel_my_order(order_id: str, ctx: ToolContext = Depends(get_tool_context)):
    """3. Cancel one of your own Pending orders (409 if it has already shipped).

    Calling this endpoint is itself the customer's explicit confirmation. (In the chat,
    the agent must ask for a yes/no first: see approval.py.) For a paid order, a
    SIMULATED refund is initiated in the same transaction and returned in "refund".
    """
    # 3a. Ownership + eligibility, then the locked, committed cancellation + refund (tools.py 6)
    eligibility = raise_for_tool_error(check_cancellation_eligibility(ctx, order_id))
    if not eligibility["eligible"]:
        raise_for_tool_error({"success": False, "error_code": "not_eligible", "error": eligibility["reason"]})
    return raise_for_tool_error(cancel_order(ctx, order_id))


@router.get("/{order_id}/refund", response_model=RefundOut)
def read_order_refund(order_id: str, ctx: ToolContext = Depends(get_tool_context)):
    """4. The refund of one of your orders (404 if the order is not yours or has no refund)."""
    result = raise_for_tool_error(get_refund_status(ctx, order_id))
    if not result["refund_found"]:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=result["message"])
    return result
