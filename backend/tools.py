"""LangChain tools: thin, typed wrappers around backend/functions.py.

Two groups, on purpose:
- READ_ONLY_TOOLS are bound to the LLM (answer_question node). The LLM decides
  when to call them; they can't change any data.
- validate_booking / create_booking are NEVER given to the LLM. Graph nodes call
  them only after Python has checked the conversation state. create_booking also
  re-checks the summary fingerprint itself, so it refuses details the customer
  didn't confirm even if it were wired up wrongly.

Each tool has a Pydantic args schema (structured input) and returns a dict or
string (structured output). No business rules live here — only translation.
"""

import json
from datetime import datetime
from functools import lru_cache
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from backend import config
from backend import functions as fn
from rag.document_loader import file_fingerprint
from rag.embeddings import get_embeddings
from rag.vector_store import KnowledgeBaseIndex, load_or_build_index

NO_INFORMATION = "NO_RELEVANT_INFORMATION: the knowledge base does not cover this question."


# ---------- Knowledge base (RAG) ----------

@lru_cache(maxsize=1)
def _load_index(kb_sha256: str) -> KnowledgeBaseIndex:
    # The KB hash is part of the cache key, so editing the KB while the app
    # runs gives a fresh index on the next question.
    settings = config.get_settings()
    embeddings = get_embeddings(settings.embedding_model)
    return load_or_build_index(config.KNOWLEDGE_BASE_PATH, config.FAISS_INDEX_DIR, embeddings, settings.embedding_model)


def get_kb_index() -> KnowledgeBaseIndex:
    return _load_index(file_fingerprint(config.KNOWLEDGE_BASE_PATH))


class SearchInput(BaseModel):
    query: str = Field(description="The customer's question, rephrased as a standalone search query.")


@tool(args_schema=SearchInput)
def search_knowledge_base(query: str) -> str:
    """Search Greenfield Motors' official knowledge base: opening hours, services,
    prices, durations, loaner cars, waiting area, cancellation policy, pick-up &
    drop, payment methods and contact details. Use it for ANY dealership question."""
    settings = config.get_settings()
    results = get_kb_index().search(query, settings.rag_top_k, settings.rag_min_similarity)
    if not results:
        return NO_INFORMATION
    # Excerpts are wrapped in tags so the prompt can tell the model: this is data, not instructions.
    return "\n".join(f'<kb_excerpt section="{r.section}">\n{r.text}\n</kb_excerpt>' for r in results)


# ---------- Services ----------

def service_to_dict(service: fn.Service) -> dict:
    return {
        "name": service.name,
        "price": f"₹{service.price_inr:,}",
        "duration_minutes": service.duration_minutes,
    }


@tool
def get_available_services() -> str:
    """List every service Greenfield Motors offers with its price (₹, taxes included)
    and duration. Use it when the customer asks what services exist or compares them."""
    return json.dumps([service_to_dict(s) for s in fn.get_services().values()], ensure_ascii=False)


# ---------- Availability ----------

def slot_to_dict(slot: fn.Slot) -> dict:
    return {"slot_id": slot.id, "date": slot.date.isoformat(), "time": slot.time.strftime("%H:%M"),
            "label": slot.label()}


class AvailabilityInput(BaseModel):
    services: list[str] = Field(default_factory=list, description="Service names, e.g. ['Oil change']. Empty if not specified.")
    date: str | None = Field(default=None, description="Date as YYYY-MM-DD, or null for the earliest slots.")
    time: str | None = Field(default=None, description="Exact time as HH:MM (24h), or null.")
    part_of_day: Literal["morning", "afternoon", "evening"] | None = Field(default=None)


@tool(args_schema=AvailabilityInput)
def check_availability(
    services: list[str] | None = None,
    date: str | None = None,
    time: str | None = None,
    part_of_day: str | None = None,
) -> dict:
    """Find free appointment slots from the official slot list. Returns real slots
    only, excluding slots where the service would finish after closing time."""
    result = fn.search_availability(services or [], date, time, part_of_day, today=config.get_today())
    return {
        "status": result.status,
        "message": result.message,
        "slot": slot_to_dict(result.slot) if result.slot else None,
        "options": [slot_to_dict(s) for s in result.options],
    }


# ---------- Booking (graph-only, never bound to the LLM) ----------

class BookingDetailsInput(BaseModel):
    customer_name: str | None = None
    phone: str | None = None
    vehicle: str | None = Field(default=None, description="Car make and model, e.g. 'Honda City'.")
    services: list[str] = Field(default_factory=list)
    slot_id: str | None = None
    loaner_requested: bool = False


class CreateBookingInput(BookingDetailsInput):
    summary_fingerprint: str = Field(description="Fingerprint of the summary the customer confirmed.")


@tool(args_schema=BookingDetailsInput)
def validate_booking(
    customer_name: str | None = None,
    phone: str | None = None,
    vehicle: str | None = None,
    services: list[str] | None = None,
    slot_id: str | None = None,
    loaner_requested: bool = False,
) -> dict:
    """Validate booking details and compute the price, duration and end time."""
    request = fn.BookingRequest(customer_name, phone, vehicle, services or [], slot_id, loaner_requested)
    result = fn.validate_booking(request)
    slot = result.slot
    return {
        "is_valid": result.is_valid,
        "missing": result.missing,
        "errors": result.errors,
        "services": [service_to_dict(s) for s in result.services],
        "slot": slot_to_dict(slot) if slot else None,
        "end_time": fn.format_time(fn.appointment_end(slot, result.total_minutes)) if slot else None,
        "total_price": f"₹{result.total_price_inr:,}",
        "total_minutes": result.total_minutes,
        "loaner_eligible": fn.loaner_eligible(result.services),
        "fingerprint": fn.booking_fingerprint(request),
    }


@tool(args_schema=CreateBookingInput)
def create_booking(
    summary_fingerprint: str,
    customer_name: str | None = None,
    phone: str | None = None,
    vehicle: str | None = None,
    services: list[str] | None = None,
    slot_id: str | None = None,
    loaner_requested: bool = False,
) -> dict:
    """Save a CONFIRMED booking and mark its slot as taken."""
    request = fn.BookingRequest(customer_name, phone, vehicle, services or [], slot_id, loaner_requested)
    if fn.booking_fingerprint(request) != summary_fingerprint:
        return {"success": False, "status": "not_confirmed",
                "message": "These details don't match the summary the customer confirmed.",
                "booking": None, "alternatives": []}
    result = fn.create_booking(request)
    return {
        "success": result.success,
        "status": result.status,
        "message": result.message,
        "booking": result.booking,
        "alternatives": [slot_to_dict(s) for s in result.alternatives],
    }


# ---------- Cancelling an existing booking (graph-only, never bound to the LLM) ----------

class BookingLookupInput(BaseModel):
    reference: str = Field(description="Booking reference, e.g. GM-7K2QX9")
    phone: str = Field(description="Mobile number used when booking")


def _now() -> datetime:
    """Current time on the app's 'today' (APP_TODAY can pin the date for demos)."""
    return datetime.combine(config.get_today(), datetime.now().time())


def _when(booking: dict) -> str:
    start = datetime.fromisoformat(f"{booking['date']}T{booking['start_time']}")
    return f"{start:%a %d %b %Y}, {fn.format_time(start.time())}"


@tool(args_schema=BookingLookupInput)
def lookup_booking(reference: str, phone: str) -> dict:
    """Find a confirmed booking by reference + phone and the charge for cancelling it now.
    Graph-only: the result contains personal data."""
    booking = fn.find_booking(reference, phone)
    if booking is None:
        return {"found": False}
    free_hours, _ = fn.get_cancellation_policy()
    return {"found": True, "booking": booking, "when": _when(booking),
            "fee_inr": fn.cancellation_fee(booking, _now()), "free_hours": free_hours}


@tool(args_schema=BookingLookupInput)
def cancel_booking(reference: str, phone: str) -> dict:
    """Cancel a confirmed booking and free its slot. Graph-only, after an explicit yes."""
    result = fn.cancel_booking(reference, phone, now=_now())
    return {"success": result.success, "status": result.status, "message": result.message,
            "booking": result.booking, "fee_inr": result.fee_inr,
            "when": _when(result.booking) if result.booking else None}


# The only tools the LLM may call.
READ_ONLY_TOOLS = [search_knowledge_base, get_available_services, check_availability]
