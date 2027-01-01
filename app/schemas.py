"""SupportDesk AI - Pydantic models for API requests and responses.

FastAPI uses these to validate incoming JSON (422 if invalid), to filter outgoing
data (for example, hashed_password is never returned) and to document Swagger UI.
(The LLM output schemas and the graph state live in the top-level schemas.py.)
"""

from datetime import date, datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, EmailStr, Field, StringConstraints

# Text that is stripped of surrounding spaces first, so "   " counts as empty (422)
TrimmedText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


# 1. Authentication
class UserCreate(BaseModel):
    email: EmailStr
    full_name: TrimmedText = Field(max_length=100)
    password: str = Field(min_length=8, max_length=128, description="At least 8 characters.")


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)  # Build from a SQLAlchemy User object

    id: int
    email: str
    full_name: str
    created_at: datetime | None = None


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int = Field(description="Seconds until the token expires.")


# 2. Orders and refunds (payments are simulated; amounts are text such as "24.99")
class OrderOut(BaseModel):
    order_id: str
    item: str
    status: str
    estimated_delivery: date | None
    amount: str = Field(examples=["24.99"])
    currency: str = "USD"
    payment_method: str
    payment_status: str = Field(description="Paid, Unpaid, Refund Pending or Refunded.")


class RefundOut(BaseModel):
    refund_id: str
    order_id: str
    amount: str
    currency: str
    payment_method: str
    status: str = Field(description="Initiated, Processing or Completed.")
    status_meaning: str
    money_returned: bool = Field(description="True only when the refund is Completed.")
    initiated_at: datetime | None
    completed_at: datetime | None


class CancelOut(BaseModel):
    order_id: str
    status: str
    payment_status: str
    message: str
    refund: RefundOut | None = Field(default=None, description="The refund initiated by this cancellation, if any.")
    refund_note: str | None = None


# 3. Tickets
class TicketCreate(BaseModel):
    order_id: str = Field(min_length=1, max_length=12, examples=["103"])
    issue: TrimmedText = Field(max_length=500, examples=["The keyboard arrived with a broken key."])


class TicketOut(BaseModel):
    ticket_id: str
    order_id: str
    issue: str
    status: str
    created_at: datetime | None = None


# 4. Sales leads (read-only for customers: the status is never changed through the API)
class LeadOut(BaseModel):
    lead_id: str
    product: str
    quantity: int | None
    requirements: str | None
    status: str = Field(description="New, In Progress or Closed.")
    created_at: datetime | None = None


# 5. Chat
class ChatRequest(BaseModel):
    message: TrimmedText = Field(max_length=2000, examples=["Where is my order 102?"])
    session_id: str | None = Field(
        default=None, max_length=64, description="Leave empty to start a new conversation."
    )


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    awaiting_approval: bool = Field(description="True when the agent is waiting for a yes/no answer.")
    pending_order_id: str | None = None
    tools_used: list[str] = []
    agents_used: list[str] = Field(default=[], description="The specialist agents that worked on this message.")
    sources: list[str] = Field(default=[], description="Knowledge base sources retrieved in this turn.")


class ChatMessage(BaseModel):
    role: str
    text: str


class SessionOut(BaseModel):
    session_id: str
    created_at: datetime
    message_count: int
    awaiting_approval: bool


class SessionDetail(SessionOut):
    messages: list[ChatMessage]
