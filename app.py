"""Greenfield Motors — Streamlit chat UI.

Run:  streamlit run app.py

How a message flows:
  chat input / button ─► Chatbot.send(thread_id, text) ─► LangGraph ─► reply saved in checkpointer
  The page then re-runs and redraws the whole conversation from the checkpointer.

The conversation id is kept in the URL (?c=...), so refreshing the page — or
restarting the app — resumes the same conversation.
"""

import os

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from backend import functions as fn
from backend.chatbot import Chatbot
from backend.config import MissingAPIKeyError
from frontend import components as ui
from frontend.styles import CSS

ASSISTANT_AVATAR = ":material/directions_car:"
SUGGESTIONS = [
    "What are your opening hours?",
    "How much is an oil change?",
    "Can I get a loaner car?",
    "Book a service appointment",
    "Cancel my booking",
]

st.set_page_config(page_title="Greenfield Motors · Service Assistant", page_icon="🚗", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Starting the assistant…")
def get_chatbot() -> Chatbot:
    """One Chatbot (LLM clients, FAISS index, checkpointer) shared by all browser sessions."""
    return Chatbot()


def current_thread_id() -> str:
    thread_id = st.query_params.get("c")
    if not thread_id:
        thread_id = Chatbot.new_conversation_id()
        st.query_params["c"] = thread_id
    return thread_id


def queue_message(text: str) -> None:
    """Button callback: send `text` as if the customer had typed it."""
    st.session_state["queued_message"] = text


def start_new_conversation() -> None:
    st.query_params["c"] = Chatbot.new_conversation_id()


def render_sidebar(thread_id: str) -> None:
    with st.sidebar:
        st.markdown(ui.LOGO_SVG, unsafe_allow_html=True)
        st.markdown("**Greenfield Motors**  \nService Department")
        st.button("＋ New conversation", type="primary", width="stretch", on_click=start_new_conversation)

        st.markdown('<div class="gm-side-title">Opening hours</div>', unsafe_allow_html=True)
        rows = "".join(f'<div class="gm-side-row"><span>{d}</span><span>{h}</span></div>'
                       for d, h in ui.hours_rows(fn.get_opening_hours()))
        st.markdown(rows, unsafe_allow_html=True)
        st.markdown('<div class="gm-side-title">Contact</div>', unsafe_allow_html=True)
        st.markdown(f"📞 {fn.get_contact_phone()}")
        st.caption(f"Conversation {thread_id[:8]}")


def render_slot_card(card: dict, key: str, clickable: bool) -> None:
    st.markdown(f'<div class="gm-card-title">{card["title"]}</div>', unsafe_allow_html=True)
    columns = st.columns(3)
    for i, slot in enumerate(card["slots"]):
        columns[i % 3].button(
            slot["label"].replace(" 2027", ""), key=f"{key}-{slot['slot_id']}", width="stretch",
            disabled=not clickable, on_click=queue_message, args=(f"I'd like the {slot['label']} slot",))


def render_assistant_message(text: str, cards: list[dict], key: str, is_latest: bool, booking_status: str) -> None:
    """Order: summary/confirmation card → text → action buttons and slot choices.

    The text explains what to do next ("Shall I confirm?", "Which time?"),
    so it sits between the information card and the buttons that act on it.
    """
    for card in cards:
        if card["type"] == "summary":
            st.markdown(ui.summary_card_html(card), unsafe_allow_html=True)
        elif card["type"] == "confirmed":
            st.markdown(ui.confirmed_card_html(card), unsafe_allow_html=True)
        elif card["type"] == "cancel_summary":
            st.markdown(ui.cancel_summary_card_html(card), unsafe_allow_html=True)
        elif card["type"] == "cancelled":
            st.markdown(ui.cancelled_card_html(card), unsafe_allow_html=True)

    st.markdown(ui.display_text(text, cards))

    for n, card in enumerate(cards):
        if card["type"] == "summary" and is_latest and booking_status == "awaiting_confirmation":
            confirm, cancel, _ = st.columns([1, 1, 2])
            confirm.button("Yes, confirm", key=f"{key}-yes", type="primary", width="stretch",
                           on_click=queue_message, args=("yes",))
            cancel.button("No, cancel", key=f"{key}-no", width="stretch",
                          on_click=queue_message, args=("no",))
        elif card["type"] == "cancel_summary" and is_latest:
            # Buttons only send "yes"/"no": the same confirmation gate checks them.
            yes, no, _ = st.columns([1, 1, 2])
            yes.button("Yes, cancel", key=f"{key}-cancel-yes", type="primary", width="stretch",
                       on_click=queue_message, args=("yes",))
            no.button("No, keep it", key=f"{key}-cancel-no", width="stretch",
                      on_click=queue_message, args=("no",))
        elif card["type"] == "slots" and card["slots"]:
            render_slot_card(card, f"{key}-{n}", clickable=is_latest)


def render_history(bot: Chatbot, thread_id: str) -> None:
    messages = bot.history(thread_id)
    booking_status = bot.booking_status(thread_id)
    last_ai = max((i for i, m in enumerate(messages) if isinstance(m, AIMessage)), default=-1)
    for i, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(ui.escape_markdown(message.content))
        elif isinstance(message, AIMessage):
            cards = message.additional_kwargs.get("ui_cards", [])
            with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
                render_assistant_message(message.content, cards, key=f"m{i}",
                                         is_latest=(i == last_ai), booking_status=booking_status)


def render_welcome() -> None:
    st.markdown(ui.welcome_html(), unsafe_allow_html=True)
    columns = st.columns(2)
    for i, suggestion in enumerate(SUGGESTIONS):
        columns[i % 2].button(suggestion, key=f"suggest-{i}", width="stretch",
                              on_click=queue_message, args=(suggestion,))


def load_secrets_into_env() -> None:
    """On Streamlit Community Cloud the API keys come from the app's Secrets
    (st.secrets), not from a .env file. The backend reads environment variables,
    so copy top-level text secrets there. Values already set (e.g. from .env
    locally) win, and having no secrets at all is fine."""
    try:
        secrets = dict(st.secrets)
    except FileNotFoundError:  # no secrets.toml and no cloud secrets
        return
    for name, value in secrets.items():
        if isinstance(value, str) and value.strip():
            os.environ.setdefault(name, value.strip())


def main() -> None:
    load_secrets_into_env()
    st.markdown(ui.header_html(), unsafe_allow_html=True)
    try:
        bot = get_chatbot()
    except MissingAPIKeyError as error:
        st.error(f"{error}\n\nSee README → Setup.")
        st.stop()

    thread_id = current_thread_id()
    render_sidebar(thread_id)
    if bot.history(thread_id):
        render_history(bot, thread_id)
    else:
        render_welcome()

    typed = st.chat_input("Type your message…", max_chars=1000)
    message = typed or st.session_state.pop("queued_message", None)
    if message:
        with st.chat_message("user"):
            st.markdown(ui.escape_markdown(message))
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            st.markdown(ui.TYPING_HTML, unsafe_allow_html=True)  # typing indicator while the graph runs
            bot.send(thread_id, message)
        st.rerun()


main()
