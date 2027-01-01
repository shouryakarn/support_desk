"""SupportDesk AI - /refunds endpoints. A customer only ever sees refunds for their own orders.

Refunds are SIMULATED records: they are created when a paid order is cancelled
(tools.py 6c). No money is moved by this application.
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select

from app.dependencies import get_tool_context
from app.models import Order, Refund
from app.schemas import RefundOut
from tools import ToolContext, refund_summary

router = APIRouter(prefix="/refunds", tags=["Refunds"])


def own_refunds(ctx):
    """1. Refunds are owned through their order: join orders and filter by the user's ID."""
    return select(Refund).join(Refund.order).where(Order.user_id == ctx.user_id)


@router.get("", response_model=list[RefundOut])
def list_my_refunds(ctx: ToolContext = Depends(get_tool_context)):
    """2. All refunds of the logged-in customer, newest first."""
    refunds = ctx.db.scalars(own_refunds(ctx).order_by(Refund.created_at.desc(), Refund.id))
    return [refund_summary(refund) for refund in refunds]


@router.get("/{refund_id}", response_model=RefundOut)
def read_refund(refund_id: str, ctx: ToolContext = Depends(get_tool_context)):
    """3. One of your refunds. Another customer's refund returns 404, like a missing one."""
    refund = ctx.db.scalars(own_refunds(ctx).where(Refund.id == refund_id.strip().upper())).first()
    if refund is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Refund {refund_id} was not found in your account.")
    return refund_summary(refund)
