"""The LangGraph workflow: nodes + conditional edges.

One customer message = one run of this graph, from START to END:

  classify_intent        always first: the LLM reads the message
    ├─ dealership_info   → answer_question → generate_response
    ├─ off_topic         → handle_off_topic → generate_response
    ├─ check_availability→ check_availability → (handle_unavailable_slot) → generate_response
    ├─ booking details   → collect_details → check_availability → validate_booking → show_summary
    ├─ yes / no          → confirm_booking → create_booking → generate_response
    └─ greeting / error  → generate_response
  generate_response      always last: joins the reply and asks the next question → END

Routers below are plain functions that read the state and return the next node's
name. `python -m backend.graph` prints a Mermaid diagram of the real graph.
"""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from backend import nodes
from backend.state import ChatContext, ChatState


def route_after_classify(state: ChatState) -> str:
    intent = state.get("intent")
    status = state.get("booking_status", "idle")
    has_draft = bool(state.get("services") or state.get("appointment_date"))

    if intent in ("error", "too_long"):
        return "generate_response"
    cancel_status = state.get("cancel_status", "idle")
    if intent == "cancel_booking":
        return "collect_cancellation"
    if cancel_status == "awaiting_confirmation" and intent in ("confirm", "reject"):
        return "confirm_cancellation"
    if cancel_status == "collecting" and intent == "provide_details":
        return "collect_cancellation"  # giving the reference or phone number
    if status == "awaiting_confirmation" and intent in ("confirm", "reject"):
        return "confirm_booking"
    if intent == "reject":
        return "confirm_booking" if status == "collecting" else "generate_response"
    if intent == "confirm":  # e.g. "yes" to "Would you like me to book it?"
        return "collect_details" if has_draft or status == "collecting" else "generate_response"
    if intent in ("book_appointment", "provide_details", "modify_booking"):
        return "collect_details"
    if intent == "check_availability":
        # During a booking, asking about another day is really a change to the booking.
        return "collect_details" if status in ("collecting", "awaiting_confirmation") else "check_availability"
    if intent == "dealership_info":
        return "answer_question"
    if intent == "off_topic":
        return "handle_off_topic"
    return "generate_response"  # greeting


def route_after_answer(state: ChatState) -> str:
    # A question answered mid-booking may also have completed (or changed) the
    # customer's details: if nothing is missing any more, show the summary.
    if state.get("booking_status") == "collecting" and not nodes.missing_fields(state):
        return "validate_booking"
    return "generate_response"


def route_after_collect(state: ChatState) -> str:
    if state.get("services") and state.get("appointment_date") and not state.get("selected_slot_id"):
        return "check_availability"
    if nodes.missing_fields(state):
        return "generate_response"
    return "validate_booking"


def route_after_availability(state: ChatState) -> str:
    outcome = state.get("step_outcome")
    if outcome == "unavailable":
        return "handle_unavailable_slot"
    if outcome == "slot_selected" and not nodes.missing_fields(state):
        return "validate_booking"
    return "generate_response"


def route_after_validation(state: ChatState) -> str:
    outcome = state.get("step_outcome")
    if outcome == "valid":
        return "show_summary"
    if outcome == "slot_invalid":
        return "handle_unavailable_slot"
    return "generate_response"


def route_after_confirm(state: ChatState) -> str:
    outcome = state.get("step_outcome")
    if outcome == "confirmed":
        return "create_booking"
    if outcome == "details_changed":
        return "validate_booking"
    return "generate_response"


def route_after_create(state: ChatState) -> str:
    outcome = state.get("step_outcome")
    if outcome == "slot_taken":
        return "handle_unavailable_slot"
    if outcome == "invalid":
        return "validate_booking"
    return "generate_response"


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    graph = StateGraph(ChatState, context_schema=ChatContext)

    graph.add_node("classify_intent", nodes.classify_intent)
    graph.add_node("answer_question", nodes.answer_question)
    graph.add_node("collect_details", nodes.collect_details)
    graph.add_node("check_availability", nodes.check_availability)
    graph.add_node("validate_booking", nodes.validate_booking)
    graph.add_node("show_summary", nodes.show_summary)
    graph.add_node("confirm_booking", nodes.confirm_booking)
    graph.add_node("create_booking", nodes.create_booking)
    graph.add_node("handle_unavailable_slot", nodes.handle_unavailable_slot)
    graph.add_node("handle_off_topic", nodes.handle_off_topic)
    graph.add_node("collect_cancellation", nodes.collect_cancellation)
    graph.add_node("confirm_cancellation", nodes.confirm_cancellation)
    graph.add_node("generate_response", nodes.generate_response)

    graph.add_edge(START, "classify_intent")
    graph.add_conditional_edges("classify_intent", route_after_classify, [
        "answer_question", "handle_off_topic", "check_availability", "collect_details",
        "confirm_booking", "collect_cancellation", "confirm_cancellation", "generate_response"])
    graph.add_conditional_edges("collect_details", route_after_collect,
                                ["check_availability", "validate_booking", "generate_response"])
    graph.add_conditional_edges("check_availability", route_after_availability,
                                ["handle_unavailable_slot", "validate_booking", "generate_response"])
    graph.add_conditional_edges("validate_booking", route_after_validation,
                                ["show_summary", "handle_unavailable_slot", "generate_response"])
    graph.add_conditional_edges("confirm_booking", route_after_confirm,
                                ["create_booking", "validate_booking", "generate_response"])
    graph.add_conditional_edges("create_booking", route_after_create,
                                ["handle_unavailable_slot", "validate_booking", "generate_response"])
    graph.add_edge("show_summary", "generate_response")
    graph.add_edge("handle_unavailable_slot", "generate_response")
    graph.add_edge("handle_off_topic", "generate_response")
    graph.add_conditional_edges("answer_question", route_after_answer, ["validate_booking", "generate_response"])
    graph.add_edge("collect_cancellation", "generate_response")
    graph.add_edge("confirm_cancellation", "generate_response")
    graph.add_edge("generate_response", END)

    return graph.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    print(build_graph().get_graph().draw_mermaid())
