"""LangGraph state and runtime context.

ChatState   - everything remembered about ONE conversation. LangGraph saves it
              in the checkpointer after every turn (keyed by thread_id), so a
              conversation can resume after a restart. This is conversation
              memory, NOT booking storage: real bookings live in bookings.json.

ChatContext - things nodes need that are NOT conversation data (the LLM
              functions, today's date). Passed per call, never checkpointed.
              Tests swap in fake LLM functions here.
"""

from dataclasses import dataclass
from datetime import date
from typing import Annotated, Callable, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

BookingStatus = Literal["idle", "collecting", "awaiting_confirmation", "confirmed"]
ConfirmationStatus = Literal["none", "pending", "confirmed", "rejected"]


class ChatState(TypedDict, total=False):
    # --- conversation ---
    conversation_id: str
    messages: Annotated[list[AnyMessage], add_messages]  # add_messages appends instead of overwriting
    intent: str
    turn_analysis: dict  # the LLM's structured reading of the latest message

    # --- booking draft (collected one question at a time) ---
    customer_name: str | None
    phone: str | None
    vehicle: str | None  # make and model
    services: list[str]  # official service names
    appointment_date: str | None  # YYYY-MM-DD
    appointment_time: str | None  # HH:MM
    part_of_day: str | None
    selected_slot_id: str | None
    loaner_requested: bool
    missing_fields: list[str]

    # --- booking lifecycle ---
    booking_status: BookingStatus
    confirmation_status: ConfirmationStatus
    booking_summary: dict | None  # what the customer was shown
    summary_fingerprint: str | None  # hash of the details in that summary
    booking_reference: str | None  # set only after the backend saved the booking

    # --- cancelling an existing booking (reference + phone must both match) ---
    cancel_status: Literal["idle", "collecting", "awaiting_confirmation"]
    cancel_reference: str | None
    cancel_phone: str | None

    # --- per-turn scratch space (reset at the start of every turn) ---
    step_outcome: str  # how the last node went; routers read this
    response_parts: list[str]  # sentences that generate_response joins into the reply
    ui_cards: list[dict]  # structured extras for the UI: slots, summary, confirmation
    last_availability: dict | None


@dataclass(frozen=True)
class ChatContext:
    # analyze(history, draft, stage, today) -> TurnAnalysis
    analyze: Callable
    # answer(history, today) -> str
    answer: Callable
    today: date
