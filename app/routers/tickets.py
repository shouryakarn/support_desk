"""SupportDesk AI - /tickets endpoints. A customer only ever sees their own tickets."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select

from app.dependencies import get_tool_context, raise_for_tool_error
from app.models import Ticket
from app.schemas import TicketCreate, TicketOut
from tools import ToolContext, create_ticket

router = APIRouter(prefix="/tickets", tags=["Tickets"])


def ticket_out(ticket):
    return TicketOut(ticket_id=ticket.id, order_id=str(ticket.order_id), issue=ticket.issue,
                     status=ticket.status, created_at=ticket.created_at)


@router.get("", response_model=list[TicketOut])
def list_my_tickets(ctx: ToolContext = Depends(get_tool_context)):
    """1. All tickets of the logged-in customer, newest first."""
    tickets = ctx.db.scalars(
        select(Ticket).where(Ticket.user_id == ctx.user_id).order_by(Ticket.created_at.desc(), Ticket.id)
    )
    return [ticket_out(ticket) for ticket in tickets]


@router.post("", response_model=TicketOut, status_code=status.HTTP_201_CREATED)
def open_ticket(ticket_in: TicketCreate, ctx: ToolContext = Depends(get_tool_context)):
    """2. Open a ticket for one of your own orders (404 for anyone else's order)."""
    result = raise_for_tool_error(create_ticket(ctx, ticket_in.order_id, ticket_in.issue))
    return ticket_out(ctx.db.get(Ticket, result["ticket_id"]))


@router.get("/{ticket_id}", response_model=TicketOut)
def read_ticket(ticket_id: str, ctx: ToolContext = Depends(get_tool_context)):
    """3. One of your own tickets. Another customer's ticket returns 404."""
    ticket = ctx.db.scalars(
        select(Ticket).where(Ticket.id == ticket_id.strip().upper(), Ticket.user_id == ctx.user_id)
    ).first()
    if ticket is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Ticket {ticket_id} was not found in your account.")
    return ticket_out(ticket)
