"""Small HTML/Streamlit building blocks for app.py.

SECURITY: card values include customer input (name, car). Every value goes
through html.escape before it is put into HTML, so a customer typing
"<script>" as their name cannot inject markup into the page.
"""

import html
import re

LOGO_SVG = """
<svg class="gm-logo" viewBox="0 0 44 44" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Greenfield Motors logo">
  <rect width="44" height="44" rx="12" fill="#0B1F3A"/>
  <path d="M10 27.5h24l-2.6-6.2a3 3 0 0 0-2.8-1.8H15.4a3 3 0 0 0-2.8 1.8z" fill="none" stroke="#fff" stroke-width="2" stroke-linejoin="round"/>
  <circle cx="16" cy="28.5" r="2.6" fill="#2563EB" stroke="#fff" stroke-width="1.6"/>
  <circle cx="28" cy="28.5" r="2.6" fill="#2563EB" stroke="#fff" stroke-width="1.6"/>
  <path d="M14 15.5h16" stroke="#60A5FA" stroke-width="2" stroke-linecap="round"/>
</svg>
"""

TYPING_HTML = '<div class="gm-typing" aria-label="Assistant is typing"><span></span><span></span><span></span></div>'


def header_html() -> str:
    return f"""
<div class="gm-header">
  {LOGO_SVG}
  <div class="gm-brand">
    <h1>Greenfield Motors</h1>
    <p>Service Department · Virtual Assistant</p>
  </div>
  <div class="gm-status">Online</div>
</div>"""


def welcome_html() -> str:
    return """
<div class="gm-welcome">
  <h2>How can we help with your car today?</h2>
  <p>Ask about services, prices and opening hours — or book a service appointment.</p>
</div>"""


def _row(label: str, value: str, extra_class: str = "") -> str:
    return f'<div class="gm-row {extra_class}"><span>{html.escape(label)}</span><span>{html.escape(value)}</span></div>'


def summary_card_html(card: dict) -> str:
    rows = [
        _row("Name", card["customer_name"]),
        _row("Phone", card["phone"]),
        _row("Car", card["vehicle"]),
        *[_row(f"{s['name']} · {s['duration_minutes']} min", s["price"]) for s in card["services"]],
        _row("When", f"{card['when']} – {card['end_time']}"),
    ]
    if card.get("loaner_requested"):
        rows.append(_row("Loaner car", "Requested"))
    rows.append(_row("Total", card["total_price"], "gm-total"))
    return f'<div class="gm-card"><div class="gm-card-title">Booking summary</div>{"".join(rows)}</div>'


def confirmed_card_html(card: dict) -> str:
    booking = card["booking"]
    return f"""
<div class="gm-card gm-success">
  <div class="gm-card-title">✓ Booking confirmed</div>
  <div class="gm-ref">{html.escape(booking["reference"])}</div>
  {_row("Service", " + ".join(booking["services"]))}
  {_row("When", card["when"])}
  {_row("Car", booking["vehicle"])}
  {_row("Total", f"₹{booking['total_price_inr']:,}", "gm-total")}
  <div class="gm-note">Please keep this reference number for your visit.</div>
</div>"""


def cancel_summary_card_html(card: dict) -> str:
    fee = f"₹{card['fee_inr']:,} charge" if card["fee_inr"] else "Free"
    rows = [
        _row("Reference", card["reference"]),
        _row("Service", " + ".join(card["services"])),
        _row("When", card["when"]),
        _row("Car", card["vehicle"]),
        _row("Cancellation", fee, "gm-total"),
    ]
    return f'<div class="gm-card"><div class="gm-card-title">Cancel this booking?</div>{"".join(rows)}</div>'


def cancelled_card_html(card: dict) -> str:
    fee = f"₹{card['fee_inr']:,} cancellation charge" if card["fee_inr"] else "No cancellation charge"
    return f"""
<div class="gm-card gm-cancelled">
  <div class="gm-card-title">Booking cancelled</div>
  <div class="gm-ref">{html.escape(card["reference"])}</div>
  {_row("Was", card["when"])}
  <div class="gm-note">{html.escape(fee)} · the slot is free again.</div>
</div>"""


def display_text(text: str, cards: list[dict]) -> str:
    """The bot's text for display: parts shown as cards are removed, and single
    newlines become markdown line breaks."""
    for card in cards:
        replaced = card.get("replaces_text")
        if replaced:
            text = text.replace(replaced, "")
    text = re.sub(r":\s*\n\s*\n", ":\n\n", text)          # tidy "slots:" left without its list
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text.replace("\n", "  \n")


def escape_markdown(text: str) -> str:
    """Show customer text literally (no markdown/HTML formatting)."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~])", r"\\\1", text)


def hours_rows(opening_hours: dict) -> list[tuple[str, str]]:
    """Group days with the same hours: [('Mon–Fri', '8:00 AM – 6:00 PM'), ...]."""
    def fmt(value) -> str:
        if value is None:
            return "Closed"
        return " – ".join(t.strftime("%I:%M %p").lstrip("0") for t in value)

    groups: list[tuple[list[str], str]] = []
    for day, value in opening_hours.items():
        label = fmt(value)
        if groups and groups[-1][1] == label:
            groups[-1][0].append(day[:3])
        else:
            groups.append(([day[:3]], label))
    return [(f"{days[0]}–{days[-1]}" if len(days) > 1 else days[0], label) for days, label in groups]
