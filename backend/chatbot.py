"""Chatbot facade: the one class the UI (or a test) talks to.

    bot = Chatbot()
    thread_id = Chatbot.new_conversation_id()
    reply = bot.send(thread_id, "How much is an oil change?")

Each conversation has its own thread_id. LangGraph's SqliteSaver checkpointer
stores the conversation state after every turn in data/checkpoints.sqlite, so
`send` with the same thread_id continues where it left off - even after an
app restart.
"""

import logging
import sqlite3
import uuid
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from backend import config
from backend.functions import get_contact_phone
from backend.graph import build_graph
from backend.llm import analyze_turn, answer_question, make_llm
from backend.state import ChatContext
from backend.tools import get_kb_index

logger = logging.getLogger(__name__)


@dataclass
class ChatReply:
    text: str
    ui_cards: list[dict]
    booking_status: str
    booking_reference: str | None


class Chatbot:
    def __init__(self, context: ChatContext | None = None, checkpoint_path: Path | None = None):
        """`context` lets tests inject fake LLM functions; by default Groq is used."""
        config.ensure_data_files()
        if context is None:
            settings = config.get_settings()
            keys = config.get_groq_api_keys()  # raises MissingAPIKeyError if none
            # Groq's free tier limits each model PER ACCOUNT (8,000 tokens/min,
            # 200,000 tokens/day). Every (model, key) pair has its own budget, so
            # each call gets a chain of backups:
            #   same model on the other accounts -> other models on every account.
            # LangChain's with_fallbacks walks the chain only when a call fails.
            per_model = {name: [make_llm(name, key) for key in keys]
                         for name in (settings.llm_model, settings.answer_model, settings.backup_model)}
            main, *main_other_keys = per_model[settings.llm_model]
            answer, *answer_other_keys = per_model[settings.answer_model]
            backups = per_model[settings.backup_model]
            context = ChatContext(
                analyze=partial(analyze_turn, main,
                                [*main_other_keys, *per_model[settings.answer_model], *backups]),
                answer=partial(answer_question, answer,
                               [*answer_other_keys, *per_model[settings.llm_model], *backups]),
                today=config.get_today(),
            )
            get_kb_index()  # load/build FAISS now, so the first question isn't slow
        self.context = context
        connection = sqlite3.connect(str(checkpoint_path or config.CHECKPOINT_DB_PATH), check_same_thread=False)
        self.graph = build_graph(SqliteSaver(connection))

    @staticmethod
    def new_conversation_id() -> str:
        return uuid.uuid4().hex

    def send(self, thread_id: str, text: str) -> ChatReply:
        run_config = {"configurable": {"thread_id": thread_id}}
        context = replace(self.context, today=config.get_today())  # fresh date every message
        try:
            state = self.graph.invoke(
                {"messages": [HumanMessage(text)], "conversation_id": thread_id},
                run_config,
                context=context,
            )
        except Exception:  # a bug must never crash the chat or leak a stack trace to the customer
            logger.exception("Graph run failed for thread %s", thread_id)
            return ChatReply(
                text=("Sorry, something went wrong on our side and nothing was booked. Please try again, "
                      f"or call us on {get_contact_phone()}."),
                ui_cards=[], booking_status="error", booking_reference=None)
        last = state["messages"][-1]
        return ChatReply(
            text=last.content,
            ui_cards=last.additional_kwargs.get("ui_cards", []),
            booking_status=state.get("booking_status", "idle"),
            booking_reference=state.get("booking_reference"),
        )

    def _saved_state(self, thread_id: str) -> dict:
        return self.graph.get_state({"configurable": {"thread_id": thread_id}}).values

    def history(self, thread_id: str) -> list[AnyMessage]:
        """All messages of a conversation, restored from the checkpointer."""
        return self._saved_state(thread_id).get("messages", [])

    def booking_status(self, thread_id: str) -> str:
        return self._saved_state(thread_id).get("booking_status", "idle")
