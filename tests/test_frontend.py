"""Phase 7 tests: UI helpers and a headless run of the Streamlit app."""

from streamlit.testing.v1 import AppTest

from backend import config
from backend import functions as fn
from frontend import components as ui

APP_PATH = str(config.PROJECT_ROOT / "app.py")

SUMMARY_CARD = {
    "customer_name": "Asha Rao", "phone": "9876543210", "vehicle": "Honda City",
    "services": [{"name": "Oil change", "price": "₹2,500", "duration_minutes": 45}],
    "when": "Mon 11 Jan 2027, 9:00 AM", "end_time": "9:45 AM", "total_price": "₹2,500",
    "loaner_requested": False,
}


def test_customer_input_is_html_escaped_in_cards():
    card = {**SUMMARY_CARD, "customer_name": "<script>alert('x')</script>", "vehicle": "<img src=x onerror=alert(1)>"}
    rendered = ui.summary_card_html(card)
    assert "<script>" not in rendered and "<img" not in rendered
    assert "&lt;script&gt;" in rendered


def test_confirmed_card_shows_reference():
    booking = {"reference": "GM-ABC234", "services": ["Oil change"], "vehicle": "Honda City", "total_price_inr": 2500}
    rendered = ui.confirmed_card_html({"booking": booking, "when": "Mon 11 Jan 2027, 9:00 AM"})
    assert "GM-ABC234" in rendered and "₹2,500" in rendered


def test_text_shown_as_a_card_is_not_repeated():
    slots = "• Mon 11 Jan 2027, 9:00 AM\n• Mon 11 Jan 2027, 3:00 PM"
    text = f"Free slots on Mon 11 Jan:\n{slots}\n\nWould you like me to book one of these?"
    shown = ui.display_text(text, [{"type": "slots", "replaces_text": slots}])
    assert "9:00 AM" not in shown and "Would you like me to book" in shown


def test_customer_markdown_is_shown_literally():
    assert ui.escape_markdown("**bold** <b>") == r"\*\*bold\*\* \<b\>"


def test_opening_hours_are_grouped_for_the_sidebar(isolated_data):
    assert ui.hours_rows(fn.get_opening_hours()) == [
        ("Mon–Fri", "8:00 AM – 6:00 PM"), ("Sat", "9:00 AM – 2:00 PM"), ("Sun", "Closed")]


def test_app_shows_a_clear_error_without_an_api_key(isolated_data, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.chdir(isolated_data)  # no .streamlit/secrets.toml here, so no key from secrets either
    app = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not app.exception
    assert "GROQ_API_KEY is not set" in app.error[0].value


def test_cancel_cards_escape_customer_input():
    card = {"reference": "GM-ABC234", "services": ["Oil change"], "when": "Mon 11 Jan 2027, 9:00 AM",
            "vehicle": "<script>x</script>", "fee_inr": 300}
    rendered = ui.cancel_summary_card_html(card)
    assert "<script>" not in rendered and "₹300 charge" in rendered
    assert "GM-ABC234" in ui.cancelled_card_html({**card, "fee_inr": 0})


def test_cancellation_text_is_not_repeated_under_its_card(isolated_data):
    from tests.test_graph import book_and_get_reference, cancel_script, make_bot, talk
    bot, llm = make_bot(isolated_data)
    ref = book_and_get_reference(bot)
    llm.script.update(cancel_script(ref))
    summary = talk(bot, "c1", f"Cancel {ref}, my number is 9876543210")
    done = talk(bot, "c1", "yes")
    for reply in (summary, done):
        shown = ui.display_text(reply.text, reply.ui_cards)
        assert "free of charge" not in shown  # the card already shows "Free"
    assert "Shall I cancel this booking?" in ui.display_text(summary.text, summary.ui_cards)


def test_app_reads_the_api_key_from_streamlit_secrets(isolated_data, monkeypatch):
    """Streamlit Cloud provides keys only through st.secrets, never a .env file."""
    for name in ("GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(isolated_data)  # only the secret set below, not the local secrets.toml
    app = AppTest.from_file(APP_PATH, default_timeout=60)
    app.secrets["GROQ_API_KEY"] = "gsk_test_key_from_cloud_secrets"
    app.run()
    assert not app.exception
    assert not app.error  # no "GROQ_API_KEY is not set"
    assert "How can we help" in "".join(m.value for m in app.markdown)
