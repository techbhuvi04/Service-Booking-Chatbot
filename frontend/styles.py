"""CSS for the Streamlit app: light, premium, navy text with subtle blue accents.

Streamlit renders standard components with `data-testid` attributes; we style
those (e.g. stChatMessage) plus our own `gm-*` classes used in components.py.
"""

NAVY = "#0B1F3A"
SLATE = "#5B6B82"
BLUE = "#2563EB"
BORDER = "#E3E9F2"

CSS = f"""
<style>
:root {{
  --gm-navy: {NAVY}; --gm-slate: {SLATE}; --gm-blue: {BLUE}; --gm-border: {BORDER};
  --gm-font: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, "Helvetica Neue", Arial, sans-serif;
}}
html, body, [class*="css"] {{ font-family: var(--gm-font); }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMainBlockContainer"] {{ max-width: 860px; padding-top: 1.5rem; padding-bottom: 7rem; }}

/* ---------- header ---------- */
.gm-header {{
  display: flex; align-items: center; gap: 14px;
  background: #fff; border: 1px solid var(--gm-border); border-radius: 18px;
  padding: 14px 20px; box-shadow: 0 1px 2px rgba(11,31,58,.04), 0 8px 24px rgba(11,31,58,.05);
  margin-bottom: 1.25rem;
}}
.gm-logo {{ width: 44px; height: 44px; flex: none; }}
.gm-brand {{ flex: 1; min-width: 0; }}
.gm-brand h1 {{ font-size: 1.2rem; font-weight: 700; color: var(--gm-navy); margin: 0; padding: 0; letter-spacing: -.01em; }}
.gm-brand p {{ font-size: .85rem; color: var(--gm-slate); margin: 2px 0 0; }}
.gm-status {{
  font-size: .78rem; font-weight: 600; color: #127A4B; background: #EAF7F0;
  border-radius: 999px; padding: 5px 11px; white-space: nowrap;
}}
.gm-status::before {{ content: "●"; margin-right: 6px; font-size: .7rem; }}

/* ---------- chat bubbles ---------- */
[data-testid="stChatMessage"] {{ background: transparent; padding: .25rem 0; gap: .6rem; }}
[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] {{
  background: #fff; border: 1px solid var(--gm-border); border-radius: 4px 16px 16px 16px;
  padding: .7rem 1rem; color: var(--gm-navy); box-shadow: 0 1px 2px rgba(11,31,58,.04);
}}
/* customer messages: right-aligned blue bubble, no avatar (row-reverse + flex-start = right edge) */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{ flex-direction: row-reverse; justify-content: flex-start; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageAvatarUser"] {{ display: none; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {{
  background: var(--gm-blue); border-color: var(--gm-blue); color: #fff;
  border-radius: 16px 4px 16px 16px; flex: 0 1 auto; max-width: 80%; margin: 0;
}}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p {{ color: #fff; }}
[data-testid="stChatMessageContent"] p {{ margin-bottom: .35rem; line-height: 1.55; }}

/* ---------- cards ---------- */
.gm-card {{
  background: #fff; border: 1px solid var(--gm-border); border-radius: 14px;
  padding: 14px 16px; margin: .5rem 0 .4rem;
}}
.gm-card-title {{
  font-size: .72rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
  color: var(--gm-slate); margin-bottom: 10px;
}}
.gm-row {{ display: flex; justify-content: space-between; gap: 16px; padding: 6px 0; font-size: .92rem; }}
.gm-row + .gm-row {{ border-top: 1px dashed var(--gm-border); }}
.gm-row span:first-child {{ color: var(--gm-slate); }}
.gm-row span:last-child {{ color: var(--gm-navy); font-weight: 600; text-align: right; }}
.gm-total {{ border-top: 1px solid var(--gm-border) !important; margin-top: 4px; padding-top: 10px; }}
.gm-total span:last-child {{ color: var(--gm-blue); font-size: 1.05rem; }}
.gm-note {{ font-size: .8rem; color: var(--gm-slate); margin-top: 8px; }}

.gm-success {{ border-color: #BFE6D0; background: linear-gradient(180deg, #F3FBF7 0%, #fff 60%); }}
.gm-success .gm-card-title {{ color: #127A4B; }}
.gm-cancelled {{ background: #F7F9FC; }}
.gm-cancelled .gm-ref {{ text-decoration: line-through; color: var(--gm-slate); }}
.gm-ref {{ font-size: 1.6rem; font-weight: 800; letter-spacing: .08em; color: var(--gm-navy); margin: 2px 0 6px; }}

/* ---------- buttons (slot chips, confirm/cancel, suggestions) ---------- */
.stButton > button {{
  border-radius: 999px; border: 1px solid var(--gm-border); background: #fff; color: var(--gm-navy);
  font-size: .85rem; padding: .3rem .9rem; transition: all .15s ease;
}}
.stButton > button:hover {{ border-color: var(--gm-blue); color: var(--gm-blue); background: #F2F6FF; }}
.stButton > button[kind="primary"] {{ background: var(--gm-blue); border-color: var(--gm-blue); color: #fff; }}
.stButton > button[kind="primary"]:hover {{ background: #1D4ED8; color: #fff; }}

/* ---------- typing indicator ---------- */
.gm-typing {{ display: inline-flex; gap: 5px; align-items: center; padding: 4px 2px; }}
.gm-typing span {{
  width: 7px; height: 7px; border-radius: 50%; background: #9AA8BC;
  animation: gm-bounce 1.2s infinite ease-in-out;
}}
.gm-typing span:nth-child(2) {{ animation-delay: .15s; }}
.gm-typing span:nth-child(3) {{ animation-delay: .3s; }}
@keyframes gm-bounce {{ 0%, 80%, 100% {{ transform: translateY(0); opacity: .45; }} 40% {{ transform: translateY(-5px); opacity: 1; }} }}

/* ---------- welcome + sidebar ---------- */
.gm-welcome {{ text-align: center; padding: 1.5rem 1rem .5rem; color: var(--gm-slate); }}
.gm-welcome h2 {{ color: var(--gm-navy); font-size: 1.35rem; font-weight: 700; margin-bottom: .35rem; }}
[data-testid="stSidebar"] {{ background: #fff; border-right: 1px solid var(--gm-border); }}
.gm-side-title {{ font-size: .72rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: var(--gm-slate); margin: 1rem 0 .4rem; }}
.gm-side-row {{ display: flex; justify-content: space-between; font-size: .86rem; padding: 3px 0; color: var(--gm-navy); }}
.gm-side-row span:last-child {{ color: var(--gm-slate); }}

@media (max-width: 640px) {{
  .gm-header {{ padding: 12px 14px; }}
  .gm-status {{ display: none; }}
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {{ max-width: 92%; }}
}}
</style>
"""
