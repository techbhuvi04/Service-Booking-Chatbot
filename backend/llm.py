"""The two LLM calls, using ChatGroq through LangChain.

1. analyze_turn    - structured output (intent + booking fields) via JSON schema.
2. answer_question - tool-calling loop over READ_ONLY_TOOLS (RAG answers).

Any Groq/network failure is converted to LLMUnavailableError so the graph can
reply with a safe fallback instead of crashing.
"""

import json
import logging
from datetime import date
from typing import Literal

import groq
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from backend import functions as fn
from backend.prompts import ANALYZE_PROMPT, ANSWER_PROMPT
from backend.tools import READ_ONLY_TOOLS, search_knowledge_base

logger = logging.getLogger(__name__)

HISTORY_MESSAGES = 12  # how much recent conversation the LLM sees
MAX_TOOL_ROUNDS = 3

Intent = Literal[
    "greeting", "dealership_info", "check_availability", "book_appointment",
    "provide_details", "modify_booking", "confirm", "reject", "off_topic", "cancel_booking",
]


class LLMUnavailableError(RuntimeError):
    """The LLM could not be reached or returned something unusable."""

    def __init__(self, message: str, rate_limited: bool = False):
        super().__init__(message)
        self.rate_limited = rate_limited  # Groq free tier: 8,000 tokens/minute per model


def _unavailable(error: Exception) -> LLMUnavailableError:
    rate_limited = isinstance(error, groq.RateLimitError) or getattr(error, "status_code", None) == 429
    return LLMUnavailableError(str(error), rate_limited=rate_limited)


class TurnAnalysis(BaseModel):
    """What the LLM understood from the latest customer message.

    Every field is required-but-nullable (no defaults): Groq's strict JSON-schema
    mode needs every property listed as required.
    """

    intent: Intent
    customer_name: str | None
    phone: str | None
    vehicle: str | None = Field(description="Car make and model")
    services: list[str] | None = Field(description="Complete updated list of wanted services, exact names")
    unsupported_services: list[str] | None
    appointment_date: str | None = Field(description="YYYY-MM-DD")
    appointment_time: str | None = Field(description="HH:MM 24-hour")
    part_of_day: Literal["morning", "afternoon", "evening"] | None
    loaner_requested: bool | None
    booking_reference: str | None = Field(description="Existing booking reference, e.g. GM-7K2QX9")


def make_llm(model_name: str, api_key: str) -> ChatGroq:
    """Create a Groq chat model for one model + one account's API key.

    max_retries is low on purpose: on a rate limit (429) we would rather switch
    to the next backup quickly (see `fallbacks` below) than wait.
    """
    return ChatGroq(model=model_name, api_key=api_key, temperature=0, max_retries=1, timeout=30)


def _slot_dates() -> str:
    dates = sorted({s.date for s in fn.load_slots()})
    return ", ".join(f"{d:%A} {d.isoformat()}" for d in dates)


def analyze_turn(
    llm: ChatGroq, fallbacks: list[ChatGroq], history: list[AnyMessage], draft: dict, stage: str, today: date,
) -> TurnAnalysis:
    """Structured reading of the latest message. If `llm` fails (e.g. Groq's free
    tier limits: 8,000 tokens/min and 200,000 tokens/day PER MODEL), LangChain's
    with_fallbacks retries the same request on each backup model in turn."""
    prompt = ANALYZE_PROMPT.invoke({
        "history": history[-HISTORY_MESSAGES:],
        "today": f"{today:%A} {today.isoformat()}",
        "services": ", ".join(s.name for s in fn.get_services().values()),
        "slot_dates": _slot_dates(),
        "draft": json.dumps(draft, ensure_ascii=False),
        "stage": stage,
    })
    try:
        structured = llm.with_structured_output(TurnAnalysis, method="json_schema")
        if fallbacks:
            structured = structured.with_fallbacks(
                [backup.with_structured_output(TurnAnalysis, method="json_schema") for backup in fallbacks])
        return structured.invoke(prompt)
    except Exception as error:  # network, rate limit, invalid JSON... all handled the same way
        logger.exception("analyze_turn failed")
        raise _unavailable(error) from error


def _run_tool_calls(reply: AIMessage) -> list[ToolMessage]:
    tools_by_name = {t.name: t for t in READ_ONLY_TOOLS}
    results = []
    for call in reply.tool_calls:
        chosen = tools_by_name.get(call["name"])
        if chosen is None:  # the model asked for a tool it doesn't have (e.g. create_booking)
            results.append(ToolMessage(f"Tool '{call['name']}' is not available.", tool_call_id=call["id"]))
            continue
        try:
            results.append(chosen.invoke(call))
        except Exception as error:  # bad arguments etc. - let the model see the error
            results.append(ToolMessage(f"Tool error: {error}", tool_call_id=call["id"]))
    return results


def _forced_search(question: str) -> list[AnyMessage]:
    """Python-side grounding: run the KB search ourselves and show it to the model
    as if it had called the tool. Used when the model tried to answer without looking."""
    call_id = "forced_kb_search"
    call = AIMessage(content="", tool_calls=[{"name": search_knowledge_base.name, "args": {"query": question}, "id": call_id}])
    return [call, ToolMessage(search_knowledge_base.invoke({"query": question}), tool_call_id=call_id)]


def answer_question(llm: ChatGroq, fallbacks: list[ChatGroq], history: list[AnyMessage], today: date) -> str:
    """Answer the latest customer message using only tool results."""
    question = next((m.content for m in reversed(history) if isinstance(m, HumanMessage)), "")
    conversation = ANSWER_PROMPT.invoke({
        "history": history[-HISTORY_MESSAGES:],
        "phone": fn.get_contact_phone(),
        "today": today.isoformat(),
    }).to_messages()
    model = llm.bind_tools(READ_ONLY_TOOLS)
    if fallbacks:  # same tools on each backup model
        model = model.with_fallbacks([backup.bind_tools(READ_ONLY_TOOLS) for backup in fallbacks])
    used_a_tool = False

    try:
        for _ in range(MAX_TOOL_ROUNDS):
            reply = model.invoke(conversation)
            if reply.tool_calls:
                used_a_tool = True
                conversation += [reply, *_run_tool_calls(reply)]
            elif not used_a_tool:
                # The model answered from memory. Don't trust it: ground it and ask again.
                used_a_tool = True
                conversation += _forced_search(question)
            elif reply.content.strip():
                return _plain_text(reply.content)
    except Exception as error:
        logger.exception("answer_question failed")
        raise _unavailable(error) from error

    return unknown_answer()


# The model likes typographic characters (non-breaking hyphens/spaces). A phone
# number written with U+2011 hyphens may not dial when copied, so use plain ASCII.
_TYPOGRAPHIC = str.maketrans({"\u2010": "-", "\u2011": "-", "\u00a0": " ", "\u202f": " "})


def _plain_text(text: str) -> str:
    return text.translate(_TYPOGRAPHIC).strip()


def unknown_answer() -> str:
    return (f"I'm sorry, I don't have that information. "
            f"Please call Greenfield Motors on {fn.get_contact_phone()} and our team will help.")
