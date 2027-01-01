"""SupportDesk AI - /sales endpoints. A customer only ever sees their own sales leads.

Leads are created by the Sales Agent in the chat (tools.py 11). These endpoints are
READ-ONLY: neither customers nor the LLM can change a lead's status.
"""

from fastapi import APIRouter, Depends

from app.dependencies import get_tool_context, raise_for_tool_error
from app.schemas import LeadOut
from tools import ToolContext, get_lead_status

router = APIRouter(prefix="/sales", tags=["Sales"])


@router.get("/leads", response_model=list[LeadOut])
def list_my_leads(ctx: ToolContext = Depends(get_tool_context)):
    """1. Your most recent sales leads, newest first (the same query as the Sales Agent's tool)."""
    return raise_for_tool_error(get_lead_status(ctx))["leads"]


@router.get("/leads/{lead_id}", response_model=LeadOut)
def read_lead(lead_id: str, ctx: ToolContext = Depends(get_tool_context)):
    """2. One of your sales leads. Another customer's lead returns 404, like a missing one."""
    return raise_for_tool_error(get_lead_status(ctx, lead_id))
