"""LangGraph nodes: one function per step of the conversation.

Each node receives the current ChatState and returns ONLY the fields it changes.
Routing (which node runs next) lives in graph.py.

Who decides what:
- The LLM (via runtime.context.analyze) only *interprets* the customer's message.
- Python decides everything that matters: validation, availability, whether a
  "yes" counts as confirmation, and whether a booking is created.
- Booking replies are Python templates filled with real data, so a price, slot
  or booking reference in a reply always comes from the backend.
"""

import re

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.runtime import Runtime

from backend import functions as fn
from backend import tools
from backend.llm import LLMUnavailableError
from backend.state import ChatContext, ChatState

MAX_MESSAGE_CHARS = 1000

# The order in which missing booking details are asked for, one per turn.
# Service and time come first so we never collect personal details for a
# slot that turns out to be unavailable.
ASK_ORDER = ["services", "appointment_date", "appointment_time", "customer_name", "phone", "vehicle"]

GREETING = ("Hello! I'm the Greenfield Motors service assistant. I can answer questions about "
            "our services, prices and opening hours, check free appointment slots, and book a "
            "service for you. How can I help?")

# Statuses where the requested DATE itself is unusable (not just the time).
BAD_DATE_STATUSES = {"invalid_date", "past_date", "closed_day", "no_slots_on_date"}

AFFIRMATIVE = re.compile(
    r"^(yes|yeah|yep|yup|y|sure|ok|okay|confirm|confirmed|correct|go ahead|book it|please do|"
    r"do it|absolutely|definitely|that's right|thats right|sounds good|perfect|"
    r"haan|han|haanji|ji|theek hai|thik hai)\b"  # Hindi/Hinglish yes
)
CLEAR_NO = re.compile(  # a summary is only cancelled on a clear no, not on "hmm I guess"
    r"^(no|nope|nah|cancel|don't|dont|do not|stop|forget it|never mind|nevermind|not now|"
    r"nahi|nahin|mat karo|rehne do)\b"
)
NEGATION = re.compile(
    r"\b(no|not|don't|dont|wait|change|actually|but|cancel|instead|hold|"
    r"nahi|nahin|mat|ruko|par)\b"  # Hindi/Hinglish no / wait / but
)


# ---------------------------------------------------------------- helpers

def latest_customer_text(state: ChatState) -> str:
    return next((m.content for m in reversed(state.get("messages", [])) if isinstance(m, HumanMessage)), "")


def is_explicit_yes(text: str) -> bool:
    """Deterministic check that the customer really said yes.

    The LLM's 'confirm' intent alone is not enough: this regex must also pass.
    'yes please' -> True; 'ok but make it 2pm' -> False; 'hmm maybe' -> False.
    """
    cleaned = re.sub(r"[^\w\s']", " ", text.lower()).strip()
    return bool(AFFIRMATIVE.match(cleaned)) and not NEGATION.search(cleaned) and len(cleaned.split()) <= 8


def llm_error_message(error: LLMUnavailableError, state: ChatState) -> str:
    if error.rate_limited:
        saved = (" - your booking details are saved"
                 if state.get("booking_status") in ("collecting", "awaiting_confirmation") else "")
        return f"I'm getting a lot of messages right now. Please wait a few seconds and send that again{saved}."
    return f"Sorry, I'm having trouble right now. Please try again in a moment, or call us on {fn.get_contact_phone()}."


BOOKING_CLAIM = re.compile(
    r"\b(is|are|has been|have been|was|been)( now| all)? (confirmed|booked|reserved|scheduled)\b"
    r"|\bI(?:'ve| have)? (booked|reserved|scheduled|confirmed)\b"
    r"|\bproceed with the booking\b",
    re.I,
)


def drop_booking_claims(answer: str) -> str:
    """Remove sentences where the Q&A model talks about the booking itself
    ("Your inspection is confirmed for Thursday"). Only the booking nodes may say
    that, and only after the backend saved the booking."""
    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
    kept = [s for s in sentences if not BOOKING_CLAIM.search(s)]
    return " ".join(kept)


def booking_request(state: ChatState) -> dict:
    """The booking details from state, in the tools' argument format."""
    return {
        "customer_name": state.get("customer_name"),
        "phone": state.get("phone"),
        "vehicle": state.get("vehicle"),
        "services": state.get("services") or [],
        "slot_id": state.get("selected_slot_id"),
        "loaner_requested": bool(state.get("loaner_requested")),
    }


def missing_fields(state: ChatState) -> list[str]:
    has_slot = bool(state.get("selected_slot_id"))
    missing = []
    for name in ASK_ORDER:
        if name in ("appointment_date", "appointment_time") and has_slot:
            continue
        if not state.get(name):
            missing.append(name)
    return missing


def cleared_booking() -> dict:
    """Forget the appointment part of the draft (keeps name/phone/car for convenience)."""
    return {"services": [], "appointment_date": None, "appointment_time": None, "part_of_day": None,
            "selected_slot_id": None, "loaner_requested": False, "booking_summary": None,
            "summary_fingerprint": None, "confirmation_status": "none"}


def slot_lines(slots: list[dict]) -> str:
    return "\n".join(f"• {s['label']}" for s in slots)


def slots_card(title: str, slots: list[dict]) -> dict:
    """UI card for a list of slots. `replaces_text` is the plain-text list the
    card stands in for: the UI hides it, while the full text stays in the
    conversation history so the LLM can resolve "the first one"."""
    return {"type": "slots", "title": title, "slots": slots, "replaces_text": slot_lines(slots)}


def services_text(names: list[str]) -> str:
    return " + ".join(names)


def _merge_appointment_fields(state: ChatState, analysis: dict) -> tuple[dict, list[str]]:
    """Apply service/date/time from the LLM's analysis, validating with Python."""
    updates: dict = {}
    notes: list[str] = []

    unknown = list(analysis.get("unsupported_services") or [])
    if analysis.get("services") is not None:
        found, not_offered = fn.resolve_services(analysis["services"])
        unknown += [name for name in not_offered if name not in unknown]
        new_names = [s.name for s in found]
        if new_names and new_names != state.get("services"):
            updates["services"] = new_names
            updates["selected_slot_id"] = None  # a different service may not fit the old slot
    if unknown:
        offered = ", ".join(s.name for s in fn.get_services().values())
        notes.append(f"Sorry, we don't offer {', '.join(unknown)}. Our services are: {offered}.")

    new_date = analysis.get("appointment_date")
    new_time = analysis.get("appointment_time")
    if new_date and new_date != state.get("appointment_date"):
        updates.update(appointment_date=new_date, appointment_time=new_time, selected_slot_id=None)
    elif new_time and new_time != state.get("appointment_time"):
        updates.update(appointment_time=new_time, selected_slot_id=None)
    if analysis.get("part_of_day"):
        updates["part_of_day"] = analysis["part_of_day"]
    return updates, notes


def tidy_case(text: str) -> str:
    """'asha rao' -> 'Asha Rao', 'honda city' -> 'Honda City'. Text the customer
    already capitalised ('BMW X5', 'McLaren') is left exactly as typed."""
    text = text.strip()
    return text.title() if text.islower() else text


def _merge_customer_fields(state: ChatState, analysis: dict) -> tuple[dict, list[str]]:
    """Apply name/phone/car/loaner, rejecting values that fail validation."""
    updates: dict = {}
    notes: list[str] = []
    name = analysis.get("customer_name")
    if name:
        if fn.is_valid_name(name):
            updates["customer_name"] = tidy_case(name)
        else:
            notes.append("Sorry, I couldn't read that as a name — please use letters only.")
    phone = analysis.get("phone")
    if phone:
        normalized = fn.normalize_phone(phone)
        if normalized:
            updates["phone"] = normalized
        else:
            notes.append("That phone number doesn't look right — I need a 10-digit Indian mobile number.")
    vehicle = (analysis.get("vehicle") or "").strip()
    if vehicle:
        if 2 <= len(vehicle) <= 60:
            updates["vehicle"] = tidy_case(vehicle)
        else:
            notes.append("Please give the car's make and model, for example 'Honda City'.")
    if analysis.get("loaner_requested") is not None:
        updates["loaner_requested"] = analysis["loaner_requested"]
    return updates, notes


def _changes(state: ChatState, updates: dict) -> dict:
    return {key: value for key, value in updates.items() if state.get(key) != value}


def _cancel_pending_confirmation(state: ChatState, changed: dict, notes: list[str]) -> dict:
    """If details change after the summary was shown, the old summary (and any
    'yes' to it) no longer counts: back to collecting, and a new summary follows."""
    if state.get("booking_status") == "awaiting_confirmation" and changed:
        notes.insert(0, "No problem — I've updated that.")
        return {"booking_status": "collecting", "confirmation_status": "none",
                "summary_fingerprint": None, "booking_summary": None}
    return {}


# ---------------------------------------------------------------- nodes

def classify_intent(state: ChatState, runtime: Runtime[ChatContext]) -> dict:
    """Ask the LLM what the latest message means. Also resets per-turn fields."""
    turn_reset = {"response_parts": [], "ui_cards": [], "step_outcome": "", "last_availability": None}
    text = latest_customer_text(state)
    if len(text) > MAX_MESSAGE_CHARS:
        return {**turn_reset, "intent": "too_long",
                "response_parts": ["That message is quite long — could you send a shorter version?"]}
    draft = {k: v for k, v in booking_request(state).items() if v}
    draft.update({k: state.get(k) for k in ("appointment_date", "appointment_time") if state.get(k)})
    try:
        analysis = runtime.context.analyze(
            state["messages"], draft, state.get("booking_status", "idle"), runtime.context.today)
    except LLMUnavailableError as error:
        return {**turn_reset, "intent": "error", "response_parts": [llm_error_message(error, state)]}
    return {**turn_reset, "intent": analysis.intent, "turn_analysis": analysis.model_dump()}


def answer_question(state: ChatState, runtime: Runtime[ChatContext]) -> dict:
    """RAG answer: the LLM calls read-only tools and answers only from their results.

    During a booking, name/phone/car given in the same message ("I'm Raj, do you
    take UPI?") are kept too. Appointment changes are NOT taken here — they go
    through collect_details so availability is always re-checked.
    """
    try:
        answer = runtime.context.answer(state["messages"], runtime.context.today)
    except LLMUnavailableError as error:
        answer = llm_error_message(error, state)

    updates: dict = {}
    notes: list[str] = []
    if state.get("booking_status") in ("collecting", "awaiting_confirmation"):
        answer = drop_booking_claims(answer)
        customer, notes = _merge_customer_fields(state, state.get("turn_analysis", {}))
        changed = _changes(state, customer)
        updates = {**changed, **_cancel_pending_confirmation(state, changed, notes)}
    answer_parts = [answer] if answer else []
    return {**updates, "response_parts": [*state.get("response_parts", []), *answer_parts, *notes]}


def handle_off_topic(state: ChatState) -> dict:
    reply = ("I'm the Greenfield Motors service assistant, so I can only help with our car services — "
             "prices, opening hours, policies and booking appointments. For anything else, such as buying "
             f"a car, please call us on {fn.get_contact_phone()}. Is there anything about your car's service I can help with?")
    return {"response_parts": [*state.get("response_parts", []), reply]}


def collect_details(state: ChatState) -> dict:
    """Merge the details from this message into the booking draft."""
    analysis = state.get("turn_analysis", {})
    status = state.get("booking_status", "idle")
    base = cleared_booking() if status == "confirmed" else {}  # a new booking after a finished one
    view = {**state, **base}

    appointment, notes_a = _merge_appointment_fields(view, analysis)
    customer, notes_c = _merge_customer_fields(view, analysis)
    changed = _changes(view, {**appointment, **customer})

    notes = notes_a + notes_c
    unchanged_status = "awaiting_confirmation" if status == "awaiting_confirmation" else "collecting"
    updates = {**base, **changed, "booking_status": unchanged_status, **CANCEL_RESET,
               **_cancel_pending_confirmation(state, changed, notes)}
    return {**updates, "response_parts": [*state.get("response_parts", []), *notes]}


def check_availability(state: ChatState) -> dict:
    """Look up real slots. Booking mode selects a slot; info mode just lists options."""
    booking_mode = state.get("booking_status") in ("collecting", "awaiting_confirmation")
    updates: dict = {}
    notes: list[str] = []
    if not booking_mode:  # info question: remember what they asked about, for "what about Friday?"
        updates, notes = _merge_appointment_fields(state, state.get("turn_analysis", {}))
    view = {**state, **updates}

    result = tools.check_availability.invoke({
        "services": view.get("services") or [],
        "date": view.get("appointment_date"),
        "time": view.get("appointment_time"),
        "part_of_day": view.get("part_of_day"),
    })
    updates["last_availability"] = result
    parts = [*state.get("response_parts", []), *notes]
    service_label = f" for {services_text(view['services'])}" if view.get("services") else ""

    if result["status"] != "available":
        return {**updates, "response_parts": parts, "step_outcome": "unavailable"}

    if result["slot"]:  # an exact date + time was requested and is free
        slot = result["slot"]
        if booking_mode:
            parts.append(f"Good news — {slot['label']} is available{service_label}.")
            updates.update(selected_slot_id=slot["slot_id"], appointment_time=slot["time"])
            return {**updates, "response_parts": parts, "step_outcome": "slot_selected"}
        parts.append(f"Yes, {slot['label']} is free{service_label}. Would you like me to book it?")
        return {**updates, "response_parts": parts, "step_outcome": "info"}

    when = f" ({view['part_of_day']})" if view.get("part_of_day") else ""
    parts.append(f"{result['message'].rstrip(':')}{when}{service_label}:\n{slot_lines(result['options'])}")
    if not booking_mode:
        parts.append("Would you like me to book one of these?")
    card = slots_card(f"Available slots{service_label}", result["options"])
    return {**updates, "response_parts": parts, "ui_cards": [*state.get("ui_cards", []), card],
            "step_outcome": "options_shown"}


def handle_unavailable_slot(state: ChatState) -> dict:
    """Explain why the request can't be met and offer real alternatives."""
    result = state.get("last_availability") or {}
    parts = [*state.get("response_parts", []), result.get("message", "Sorry, that slot isn't available.")]
    updates: dict = {"selected_slot_id": None, "appointment_time": None}
    if result.get("status") in BAD_DATE_STATUSES:
        updates["appointment_date"] = None
    if result.get("status") == "unknown_service":
        offered = ", ".join(s.name for s in fn.get_services().values())
        parts.append(f"Our services are: {offered}.")
        return {**updates, "response_parts": parts}

    options = result.get("options") or []
    cards = state.get("ui_cards", [])
    if options:
        parts.append(f"Here are the nearest free slots that fit:\n{slot_lines(options)}")
        cards = [*cards, slots_card("Available alternatives", options)]
    else:
        parts.append(f"I couldn't find another free slot that fits. Please call us on {fn.get_contact_phone()}.")
    return {**updates, "response_parts": parts, "ui_cards": cards}


def validate_booking(state: ChatState) -> dict:
    """Run the backend validation; on success prepare the summary to show."""
    result = tools.validate_booking.invoke(booking_request(state))
    parts = list(state.get("response_parts", []))

    if result["is_valid"]:
        slot = result["slot"]
        summary = {
            "customer_name": state["customer_name"], "phone": state["phone"], "vehicle": state["vehicle"],
            "services": result["services"], "slot_id": slot["slot_id"], "when": slot["label"],
            "end_time": result["end_time"], "total_price": result["total_price"],
            "total_minutes": result["total_minutes"],
            "loaner_requested": bool(state.get("loaner_requested")), "loaner_eligible": result["loaner_eligible"],
        }
        return {"booking_summary": summary, "summary_fingerprint": result["fingerprint"], "step_outcome": "valid"}

    errors = result["errors"]
    updates: dict = {"booking_status": "collecting", "step_outcome": "invalid"}
    if "slot_id" in errors:
        options = tools.check_availability.invoke(
            {"services": state.get("services") or [], "date": state.get("appointment_date")})["options"]
        updates.update(step_outcome="slot_invalid",
                       last_availability={"status": "taken", "message": errors["slot_id"], "options": options})
    if "loaner_requested" in errors:
        updates["loaner_requested"] = False
        parts.append(errors["loaner_requested"] + " I've left the loaner off this booking.")
    field_by_error = {"customer_name": "customer_name", "phone": "phone", "vehicle": "vehicle", "services": "services"}
    for error_field, state_field in field_by_error.items():
        if error_field in errors:
            parts.append(errors[error_field])
            updates[state_field] = [] if state_field == "services" else None
    return {**updates, "response_parts": parts}


def show_summary(state: ChatState) -> dict:
    """Show every detail and ask for an explicit yes."""
    s = state["booking_summary"]
    service_lines = "\n".join(
        f"   – {x['name']}: {x['price']} ({x['duration_minutes']} min)" for x in s["services"])
    lines = [
        "Here's your booking summary:",
        f"• Name: {s['customer_name']}",
        f"• Phone: {s['phone']}",
        f"• Car: {s['vehicle']}",
        f"• Service(s):\n{service_lines}",
        f"• When: {s['when']} (finishes around {s['end_time']})",
        f"• Total: {s['total_price']}",
    ]
    if s["loaner_requested"]:
        lines.append("• Loaner car: requested (subject to availability)")
    summary_block = "\n".join(lines)
    text = summary_block
    if s["loaner_eligible"] and not s["loaner_requested"]:
        text += "\n\nThis service qualifies for a free loaner car (subject to availability) — just tell me if you'd like one."
    text += "\n\nShall I confirm this booking? Please reply **yes** to confirm or **no** to cancel."
    return {
        "booking_status": "awaiting_confirmation",
        "confirmation_status": "pending",
        "response_parts": [*state.get("response_parts", []), text],
        "ui_cards": [*state.get("ui_cards", []), {"type": "summary", **s, "replaces_text": summary_block}],
        "step_outcome": "summary_shown",
    }


def confirm_booking(state: ChatState) -> dict:
    """The confirmation gate. ALL of these must hold before a booking is created:
    1. we are awaiting confirmation (a summary was shown),
    2. the details still match that summary (fingerprint),
    3. the customer's actual words are an explicit yes (regex, not just the LLM).
    """
    parts = list(state.get("response_parts", []))
    clear_no = CLEAR_NO.match(re.sub(r"[^\w\s']", " ", latest_customer_text(state).lower()).strip())
    if state.get("intent") == "reject" and state.get("booking_status") == "awaiting_confirmation" and not clear_no:
        parts.append("Just to be safe, I need a clear answer: reply **yes** to confirm the booking or **no** to cancel.")
        return {"response_parts": parts, "step_outcome": "needs_explicit_yes"}
    if state.get("intent") == "reject":
        parts.append("No problem — I haven't booked anything. If you'd like a different time or service, just tell me.")
        return {**cleared_booking(), "booking_status": "idle", "confirmation_status": "rejected",
                "response_parts": parts, "step_outcome": "rejected"}

    current = fn.booking_fingerprint(fn.BookingRequest(**booking_request(state)))
    if current != state.get("summary_fingerprint"):
        parts.append("Some details changed since the summary, so here's the updated version.")
        return {"booking_status": "collecting", "confirmation_status": "none",
                "response_parts": parts, "step_outcome": "details_changed"}

    if not is_explicit_yes(latest_customer_text(state)):
        parts.append("Just to be safe, I need a clear answer: reply **yes** to confirm the booking or **no** to cancel.")
        return {"response_parts": parts, "step_outcome": "needs_explicit_yes"}

    return {"confirmation_status": "confirmed", "step_outcome": "confirmed"}


def create_booking(state: ChatState) -> dict:
    """Call the create_booking tool. Only reached after confirm_booking approved."""
    result = tools.create_booking.invoke(
        {**booking_request(state), "summary_fingerprint": state["summary_fingerprint"]})
    parts = list(state.get("response_parts", []))
    phone = fn.get_contact_phone()

    if result["success"]:
        b = result["booking"]
        confirmation = (
            f"✅ Your booking is confirmed! Your reference number is **{b['reference']}**.\n"
            f"{services_text(b['services'])} for your {b['vehicle']} on {state['booking_summary']['when']}.")
        parts += [confirmation, "To cancel later, just tell me your reference and phone number. "
                                f"To change the booking, please call us on {phone}."]
        card = {"type": "confirmed", "booking": b, "when": state["booking_summary"]["when"],
                "replaces_text": confirmation}
        return {**cleared_booking(), "booking_status": "confirmed", "confirmation_status": "confirmed",
                "booking_reference": b["reference"], "response_parts": parts,
                "ui_cards": [*state.get("ui_cards", []), card],
                "step_outcome": "created"}

    if result["status"] == "slot_taken":
        return {"booking_status": "collecting", "confirmation_status": "none", "summary_fingerprint": None,
                "booking_summary": None, "response_parts": parts, "step_outcome": "slot_taken",
                "last_availability": {"status": "taken", "options": result["alternatives"],
                                      "message": "Sorry — that slot was just booked by someone else, so I couldn't book it."}}
    if result["status"] == "duplicate":
        parts.append(f"{result['message']} Nothing new was booked. To change it, please call us on {phone}.")
        return {**cleared_booking(), "booking_status": "idle", "response_parts": parts, "step_outcome": "failed"}
    if result["status"] in ("invalid", "not_confirmed"):
        return {"booking_status": "collecting", "confirmation_status": "none", "summary_fingerprint": None,
                "response_parts": parts, "step_outcome": "invalid"}

    # busy / storage_error: nothing was saved; keep the summary so "yes" can retry.
    parts.append(f"{result['message']} You can reply **yes** to try again, or call us on {phone}.")
    return {"response_parts": parts, "step_outcome": "failed"}


# ---------------------------------------------------------------- cancelling a booking

CANCEL_RESET = {"cancel_status": "idle", "cancel_reference": None, "cancel_phone": None}


def _fee_text(fee: int, free_hours: int | None = None) -> str:
    if fee:
        return (f"Because the appointment is less than {free_hours or 4} hours away, "
                f"a cancellation charge of ₹{fee:,} applies.")
    return "Cancelling is free of charge."


def collect_cancellation(state: ChatState) -> dict:
    """Get the booking reference and phone, verify both, then show what will be cancelled.

    Both must match the same confirmed booking: there is no login, so either one
    alone would let a stranger cancel someone else's appointment.
    """
    analysis = state.get("turn_analysis", {})
    parts = list(state.get("response_parts", []))
    updates: dict = {"cancel_status": "collecting", "step_outcome": "cancel_flow"}
    if state.get("booking_status") == "awaiting_confirmation":  # a pending new booking is set aside
        updates.update(booking_status="collecting", confirmation_status="none",
                       summary_fingerprint=None, booking_summary=None)

    reference = state.get("cancel_reference")
    given_ref = (analysis.get("booking_reference") or "").strip().upper()
    if given_ref:
        if fn.REFERENCE_PATTERN.fullmatch(given_ref):
            reference = given_ref
        else:
            parts.append("That doesn't look like a booking reference — they look like GM-7K2QX9.")
    elif not reference and state.get("booking_status") == "confirmed":
        reference = state.get("booking_reference")  # "cancel it" right after booking in this chat

    phone = state.get("cancel_phone")
    if analysis.get("phone"):
        phone = fn.normalize_phone(analysis["phone"]) or phone
        if not fn.normalize_phone(analysis["phone"]):
            parts.append("That phone number doesn't look right — I need a 10-digit Indian mobile number.")
    elif not phone and reference and reference == state.get("booking_reference"):
        phone = state.get("phone")  # same conversation that made the booking
    updates.update(cancel_reference=reference, cancel_phone=phone)

    if not reference:
        parts.append("Sure, I can cancel a booking. What's the booking reference? It looks like GM-7K2QX9 "
                     "and was shown when the booking was confirmed.")
        return {**updates, "response_parts": parts}
    if not phone:
        parts.append(f"Thanks. What's the mobile number used for booking {reference}?")
        return {**updates, "response_parts": parts}

    found = tools.lookup_booking.invoke({"reference": reference, "phone": phone})
    if not found["found"]:
        parts.append(f"I couldn't find a confirmed booking with reference {reference} and that phone number. "
                     f"Please check both and send them again, or call us on {fn.get_contact_phone()}.")
        return {**updates, "cancel_reference": None, "cancel_phone": None, "response_parts": parts}

    b = found["booking"]
    summary = "\n".join([
        "Here's the booking you want to cancel:",
        f"• Reference: {b['reference']}",
        f"• Service(s): {services_text(b['services'])}",
        f"• When: {found['when']}",
        f"• Car: {b['vehicle']}",
    ])
    # The card shows the booking AND the charge, so it replaces both in the UI.
    details = f"{summary}\n\n{_fee_text(found['fee_inr'], found['free_hours'])}"
    parts += [details, "Shall I cancel this booking? Please reply **yes** to cancel it or **no** to keep it."]
    card = {"type": "cancel_summary", "reference": b["reference"], "services": b["services"],
            "when": found["when"], "vehicle": b["vehicle"], "fee_inr": found["fee_inr"],
            "replaces_text": details}
    return {**updates, "cancel_status": "awaiting_confirmation", "response_parts": parts,
            "ui_cards": [*state.get("ui_cards", []), card]}


def confirm_cancellation(state: ChatState) -> dict:
    """The cancellation gate: a shown summary + a clear yes (regex, not just the LLM)."""
    parts = list(state.get("response_parts", []))
    reference = state.get("cancel_reference")
    text = re.sub(r"[^\w\s']", " ", latest_customer_text(state).lower()).strip()

    if state.get("intent") == "reject" and CLEAR_NO.match(text):
        parts.append(f"No problem — booking {reference} is still confirmed.")
        return {**CANCEL_RESET, "response_parts": parts, "step_outcome": "cancel_flow"}
    if not is_explicit_yes(latest_customer_text(state)) or state.get("intent") != "confirm":
        parts.append(f"Just to be safe, I need a clear answer: reply **yes** to cancel booking {reference} "
                     "or **no** to keep it.")
        return {"response_parts": parts, "step_outcome": "cancel_flow"}

    result = tools.cancel_booking.invoke({"reference": reference, "phone": state.get("cancel_phone")})
    if result["status"] in ("busy", "storage_error"):  # nothing changed: let "yes" retry
        parts.append(f"{result['message']} You can reply **yes** to try again, or call us on {fn.get_contact_phone()}.")
        return {"response_parts": parts, "step_outcome": "cancel_flow"}
    if not result["success"]:
        parts.append(result["message"])
        return {**CANCEL_RESET, "response_parts": parts, "step_outcome": "cancel_flow"}

    b = result["booking"]
    message = (f"✅ Booking **{b['reference']}** ({services_text(b['services'])} on {result['when']}) has been cancelled."
               f"\n\n{_fee_text(result['fee_inr'])} The slot is now free for other customers.")
    parts.append(message)
    updates = {**CANCEL_RESET, "response_parts": parts, "step_outcome": "cancel_flow",
               "ui_cards": [*state.get("ui_cards", []), {"type": "cancelled", "reference": b["reference"],
                                                          "when": result["when"], "fee_inr": result["fee_inr"],
                                                          "replaces_text": message}]}
    if b["reference"] == state.get("booking_reference"):
        updates.update(booking_status="idle", booking_reference=None)
    return updates


def _question_for(field: str, state: ChatState) -> tuple[str, dict | None]:
    """The next question to ask, plus an optional UI card (e.g. clickable slots)."""
    services = state.get("services") or []
    if field == "services":
        offered = "\n".join(f"• {s.name} — ₹{s.price_inr:,}" for s in fn.get_services().values())
        return f"Which service would you like to book?\n{offered}", None
    if field == "appointment_date":
        options = tools.check_availability.invoke({"services": services})["options"]
        text = (f"When would you like to come in? The earliest free slots for {services_text(services)} are:\n"
                f"{slot_lines(options)}\nYou can pick one of these or name another day.")
        return text, slots_card("Earliest free slots", options)
    if field == "appointment_time":
        return "Which slot would you like? You can tap one below or type another day or time.", None
    if field == "customer_name":
        return "Could I have your name for the booking?", None
    if field == "phone":
        first_name = (state.get("customer_name") or "").split(" ")[0]
        return f"Thanks{', ' + first_name if first_name else ''}! What's the best mobile number to reach you?", None
    return "And which car is it — make and model (for example, Honda City)?", None


def generate_response(state: ChatState) -> dict:
    """Join this turn's sentences into one reply and add the next question, if any."""
    parts = list(state.get("response_parts", []))
    cards = list(state.get("ui_cards", []))
    status = state.get("booking_status", "idle")
    missing = missing_fields(state)

    cancel_turn = state.get("step_outcome") == "cancel_flow"
    if cancel_turn:
        pass  # the cancellation nodes already asked their own question
    elif status == "collecting" and missing and state.get("intent") not in ("error", "too_long"):
        if missing[0] in ("appointment_date", "appointment_time") and any(c["type"] == "slots" for c in cards):
            # Slots were already listed this turn (e.g. alternatives): don't list them twice.
            parts.append("Which slot would you like? You can tap one below or type another day or time.")
        else:
            question, card = _question_for(missing[0], state)
            parts.append(question)
            cards += [card] if card else []
    elif status == "awaiting_confirmation" and state.get("step_outcome") not in ("summary_shown", "needs_explicit_yes"):
        parts.append("Shall I go ahead and confirm your booking? Please reply **yes** or **no**.")
    if not cancel_turn and state.get("cancel_status") == "awaiting_confirmation":
        parts.append(f"Shall I cancel booking {state.get('cancel_reference')}? Please reply **yes** or **no**.")
    if not parts:
        first_turn = not any(isinstance(m, AIMessage) for m in state.get("messages", []))
        parts.append(GREETING if first_turn else "Happy to help! Is there anything else I can do for you?")

    message = AIMessage("\n\n".join(parts), additional_kwargs={"ui_cards": cards})
    return {"messages": [message], "missing_fields": missing}
