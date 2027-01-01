"""SupportDesk AI - Human-in-the-Loop (HITL) approval for order cancellations.

This file is DETERMINISTIC backend logic: no LLM is called here.

The LLM may only REQUEST a cancellation (by calling the cancel_order tool). The order is
cancelled only after the customer answers "yes" to a formal question, in three steps:

    1. request_cancellation_approval   check eligibility + ownership, store a PendingApproval
    2. (agent.py human_approval_node)  pause the graph with interrupt() and wait for yes / no
    3. execute_approved_cancellation   re-check everything, then really cancel (tools.cancel_order)

An approval is bound to ONE action, ONE order, ONE authenticated user and ONE chat session,
and it can be used only once.
"""

from pydantic import ValidationError

from schemas import PendingApproval
from tools import cancel_order, check_cancellation_eligibility, error_result, normalize_order_id, validate_tool_call

# 1. The customer replies that count as "yes" and as "no" (compared in lower case, without "." or "!")
APPROVE_REPLIES = {"yes", "y", "yes please", "confirm", "approve", "go ahead"}
REJECT_REPLIES = {"no", "n", "no thanks", "don't", "do not", "keep it", "stop"}

# 2. Phrases that show the LLM asked "Do you want me to cancel it?" in its own words
CONFIRMATION_PHRASES = ("do you want", "would you like", "shall i", "should i", "confirm", "are you sure")


def request_cancellation_approval(args, ctx):
    """3. HITL step 1: the Operations Agent asked to cancel an order. Nothing is cancelled here.

    Receives: the tool arguments written by the LLM ({"order_id": ...}) and the trusted ToolContext.
    Does:     validates the arguments, checks ownership + eligibility, prepares a PendingApproval.
    Returns:  (tool_result, pending) where pending is a PendingApproval dict, or None if refused.
    """
    # 3a. Validate the arguments the LLM sent
    error = validate_tool_call("cancel_order", args)
    if error:
        return error, None

    # 3b. Ownership + eligibility check (only Pending orders of THIS user can be cancelled)
    eligibility = check_cancellation_eligibility(ctx, args["order_id"])
    if not eligibility["success"]:
        return eligibility, None
    if not eligibility["eligible"]:
        return error_result("not_eligible", eligibility["reason"], order_id=eligibility["order_id"]), None

    # 3c. Record WHICH action on WHICH order, for WHICH user and session
    pending = PendingApproval(
        action="cancel_order",
        order_id=eligibility["order_id"],
        user_id=ctx.user_id,
        session_id=ctx.session_id,
        refund_amount=eligibility.get("refund_amount"),  # None if the order was not paid
        requested_by="operations",
    )
    result = {
        "success": True,
        "order_id": pending.order_id,
        "status": "awaiting_customer_approval",
        "message": "The order has NOT been cancelled. The system is asking the customer to confirm.",
    }
    return result, pending.model_dump()


def approval_question(pending):
    """4. The fixed yes/no question shown to the customer (written by the backend, not the LLM)."""
    refund = ""
    if pending.refund_amount:
        refund = (f"If you confirm, a refund of ${pending.refund_amount} to your original payment method "
                  "will be initiated. ")
    return (
        f"Order #{pending.order_id} is eligible for cancellation. {refund}"
        "Do you want me to cancel it? Please reply yes or no."
    )


def approval_matches(pending, order_id, ctx):
    """5. True only if the approval is for cancel_order on THIS order, by THIS user, in THIS
    session, and was requested by the Operations Agent."""
    if pending is None:
        return False
    try:
        pending = PendingApproval.model_validate(pending)
    except ValidationError:  # e.g. requested by another agent: never valid
        return False
    return (
        pending.action == "cancel_order"
        and pending.requested_by == "operations"
        and pending.order_id == normalize_order_id(order_id)
        and pending.user_id == ctx.user_id
        and pending.session_id == ctx.session_id
    )


def execute_approved_cancellation(pending, order_id, ctx):
    """6. HITL step 3: the ONLY path from the chat to tools.cancel_order.

    Receives: the stored approval, the order ID and the trusted ToolContext.
    Does:     refuses without a matching approval, then re-checks ownership and eligibility
              (something may have changed while the customer was deciding) and cancels.
    Returns:  the cancel_order tool result. The caller clears the approval (one approval = one use).
    """
    # 6a. No matching approval -> refuse
    if not approval_matches(pending, order_id, ctx):
        return {"success": False, "error": f"No customer approval found for cancelling order #{order_id}."}
    clean_id = normalize_order_id(order_id)

    # 6b. Revalidate ownership and eligibility immediately before the cancellation
    eligibility = check_cancellation_eligibility(ctx, clean_id)
    if not eligibility["success"]:
        return eligibility
    if not eligibility["eligible"]:
        return {"success": False, "order_id": clean_id, "error": eligibility["reason"]}

    # 6c. The real cancellation: cancel_order locks the row, checks again, and saves the
    #     cancellation AND the simulated refund in ONE commit (tools.py 6)
    return cancel_order(ctx, clean_id)


def cancellation_message(result):
    """7. Describe a successful cancellation and its refund WITHOUT claiming money was transferred."""
    text = f"Done. Order #{result['order_id']} has been cancelled."
    refund = result.get("refund")
    if refund:
        text += (
            f" A refund of ${refund['amount']} to your {refund['payment_method']} has been initiated "
            f"(refund {refund['refund_id']}). It has not been paid out yet; you can ask me for its status at any time."
        )
    elif result.get("refund_note"):
        text += " " + result["refund_note"]
    return text


def asks_for_cancellation_confirmation(text):
    """8. True if an LLM reply asks the customer to confirm a cancellation in its own words.

    agent.py (specialist_node) then creates a FORMAL approval instead, so a free-text "yes"
    can never be lost or misunderstood.
    """
    lowered = text.lower()
    return "cancel" in lowered and "?" in lowered and any(phrase in lowered for phrase in CONFIRMATION_PHRASES)
