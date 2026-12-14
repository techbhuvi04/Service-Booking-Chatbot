# Greenfield Motors — Service Booking Chatbot

A chatbot for the service department of a fictional car dealership. It answers questions **only** from the dealership's knowledge base, checks real appointment slots, and books service appointments through a tool call — with an explicit "yes" from the customer and no double bookings.

**Stack:** Python 3.12 · Streamlit · LangChain · LangGraph · Groq (LLM) · FAISS + fastembed (RAG) · JSON files · Pytest

## Screenshots

**1. Booking step by step:** the customer picks a service from the price list (prices come from `knowledge_base.md`), taps one of the real free slots, and the bot asks for name, phone and car one question at a time.

![Booking flow: choosing a service, picking a slot and giving details](frontend/Sample1.jpeg)

**2. Summary, explicit "yes", confirmation:** every detail is shown in a summary card; only after the customer replies **yes** is the booking saved, and the reference number (`GM-FFG35L`) is shown.

![Booking summary, confirmation and booking reference](frontend/Sample2.jpeg)

**3. Cancelling a booking:** the customer gives the booking reference and the phone number used to book (both must match), sees exactly what will be cancelled and whether a charge applies, and only a clear **yes** cancels it. The slot becomes free for other customers.

![Cancelling a booking with reference and phone verification](frontend/Cancellation.png)

---

## Contents
1. [Screenshots](#screenshots)
2. [Features](#features)
3. [Setup (fresh machine)](#setup-fresh-machine)
4. [How it works](#how-it-works)
5. [How the bot decides when to call a tool](#how-the-bot-decides-when-to-call-a-tool)
6. [Booking safety: confirmation, double booking, failures](#booking-safety)
7. [Key design decisions and why](#key-design-decisions-and-why)
8. [Assumptions](#assumptions)
9. [Testing](#testing)
10. [Known limitations](#known-limitations)
11. [What I'd do with one more week](#what-id-do-with-one-more-week)

---

## Features
- **Grounded answers** (RAG over `knowledge_base.md`): hours, services, prices, durations, loaner cars, pick-up & drop, cancellation, payment, facilities, contact. If the answer isn't in the knowledge base it says so and gives the dealership's number — it never guesses.
- **Availability** from `slots.json`: "earliest oil change", "anything free Thursday afternoon?", "what about Friday?".
- **Booking** one question at a time (service → date/time → name → phone → car), a full **summary**, and booking only after an explicit **yes**. Saved to `bookings.json`, slot marked taken, reference like `GM-7K2QX9` returned.
- **Real conversation**: remembers context, handles changes ("actually make it 2 PM", "add a car wash"), declines off-topic requests, resists prompt injection.
- **Safe under pressure**: file lock + atomic writes (no double booking even with simultaneous customers), closing-time and overlap checks, rollback if saving fails, friendly fallbacks if the LLM is down or rate-limited.
- **Cancelling a booking**: "cancel my booking GM-7K2QX9" → the customer gives the reference **and** the phone number used to book (both must match), sees what will be cancelled — including the ₹300 late-cancellation charge if the appointment is less than 4 hours away (both read from the knowledge base) — and only an explicit **yes** cancels it. The slot is freed for other customers; the record is kept with status `cancelled`.
- **Persistent conversations**: LangGraph checkpoints in SQLite; the conversation id is in the URL, so refreshing (or restarting the app) resumes the chat.
- **UI**: branded Streamlit chat with slot buttons, a summary card with Confirm/Cancel, a confirmation card with the reference, a cancellation card with Yes, cancel / No, keep it, typing indicator and "New conversation".

## Setup (fresh machine)
Requirements: **Python 3.12**, internet on first run, a free Groq API key from https://console.groq.com/keys.

```bash
git clone <this-repo-url> && cd intern-chatbot-assignment
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # then paste your key into GROQ_API_KEY=
streamlit run app.py                 # opens http://localhost:8501
```

The first start downloads the embedding model (`BAAI/bge-small-en-v1.5`, ~130 MB) and builds the FAISS index into `data/faiss_index/` — this takes ~30 s once; later starts take a few seconds.

**Useful commands**

| Command | What it does |
|---|---|
| `python -m backend.config` | Reset slots and bookings to the original `starter_data/` (run before a demo) |
| `python -m backend.graph` | Print the LangGraph workflow as a Mermaid diagram |
| `pytest` | 176 offline tests (no API key needed, ~5 s) |
| `pytest -m live` | 10 tests against the real Groq API |

**Environment variables** (`.env`, see `.env.example`)

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | Required |
| `GROQ_API_KEY_2`, `_3`… | — | Optional keys from other Groq accounts; used only when earlier keys hit a limit |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Understands each message (intent + booking details) |
| `GROQ_ANSWER_MODEL` | `openai/gpt-oss-20b` | Answers dealership questions with tools |
| `GROQ_BACKUP_MODEL` | `qwen/qwen3.8-27b` | Last-resort backup; the three models back each other up |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model (changing it rebuilds the index) |
| `RAG_TOP_K` / `RAG_MIN_SIMILARITY` | `4` / `0.50` | Retrieval size and **cosine-similarity** cut-off |
| `APP_TODAY` | real date | Pretend today is `YYYY-MM-DD` (the sample slots are all in Jan 2027) |

---

## How it works

### Architecture
```
Streamlit UI (app.py, frontend/)
      │  Chatbot.send(thread_id, text)
      ▼
backend/chatbot.py ── LangGraph app + SqliteSaver checkpointer (conversation memory)
      ▼
backend/graph.py   ── 13 nodes, conditional routing           (one run per customer message)
backend/nodes.py   ── node logic: Python decides, the LLM only interprets
      │                       │
      ▼                       ▼
backend/llm.py (Groq)     backend/tools.py ── 5 LangChain tools (thin wrappers)
  • analyze_turn               │
  • answer_question ───────────┤ read-only tools bound to the LLM
                               ▼
                    backend/functions.py ── ALL business rules (slots, hours, validation, booking)
                    rag/                 ── knowledge-base loading, embeddings, FAISS
                    data/                ── slots.json, bookings.json, FAISS index, checkpoints
```

### One customer message = one run of the graph
```mermaid
graph TD;
	START([start]) --> classify_intent;
	classify_intent -.-> answer_question;
	classify_intent -.-> check_availability;
	classify_intent -.-> collect_details;
	classify_intent -.-> confirm_booking;
	classify_intent -.-> handle_off_topic;
	classify_intent -.-> generate_response;
	answer_question -.-> validate_booking;
	answer_question -.-> generate_response;
	collect_details -.-> check_availability;
	collect_details -.-> validate_booking;
	collect_details -.-> generate_response;
	check_availability -.-> handle_unavailable_slot;
	check_availability -.-> validate_booking;
	check_availability -.-> generate_response;
	validate_booking -.-> show_summary;
	validate_booking -.-> handle_unavailable_slot;
	validate_booking -.-> generate_response;
	confirm_booking -.-> create_booking;
	confirm_booking -.-> validate_booking;
	confirm_booking -.-> generate_response;
	create_booking -.-> handle_unavailable_slot;
	create_booking -.-> validate_booking;
	create_booking -.-> generate_response;
	show_summary --> generate_response;
	handle_unavailable_slot --> generate_response;
	handle_off_topic --> generate_response;
	classify_intent -.-> collect_cancellation;
	classify_intent -.-> confirm_cancellation;
	collect_cancellation --> generate_response;
	confirm_cancellation --> generate_response;
	generate_response --> END([end]);
```
Dotted arrows are conditional edges: small router functions in `backend/graph.py` read the state and pick the next node.

| Node | Job |
|---|---|
| `classify_intent` | LLM reads the message → intent + any booking details (structured JSON) |
| `answer_question` | RAG answer via tool calls; keeps a name/phone/car given in the same message; strips any claim about the booking itself |
| `collect_details` | Merges new details into the booking draft, validating each with Python |
| `check_availability` | Real slots from `slots.json`; selects the slot or lists options |
| `handle_unavailable_slot` | Explains why (taken, closed, after closing, overlap…) and offers real alternatives |
| `validate_booking` | Full backend validation; prepares the summary + its fingerprint |
| `show_summary` | Shows every detail and asks for an explicit yes |
| `confirm_booking` | The confirmation gate (see below) |
| `create_booking` | Calls the `create_booking` tool; handles slot-taken / failure outcomes |
| `handle_off_topic` | Polite refusal + phone number for other enquiries |
| `collect_cancellation` | Gets the booking reference + phone, verifies both match one confirmed booking, shows what will be cancelled and any late charge |
| `confirm_cancellation` | Cancellation gate: a shown summary + an explicit yes; then calls the `cancel_booking` tool |
| `generate_response` | Joins the reply and asks the next missing question |

### Conversation state (`backend/state.py`)
`ChatState` holds the messages, current intent, the booking draft (name, phone, car, services, date, time, slot id, loaner), missing fields, booking status (`idle → collecting → awaiting_confirmation → confirmed`), confirmation status, the summary and its fingerprint, and the booking reference. LangGraph saves it after every message, keyed by `thread_id`. **This is conversation memory only — real bookings live in `bookings.json`.**

### RAG (`rag/`)
1. `document_loader.py` splits `knowledge_base.md` by `##` headers (one chunk per section) **plus one chunk per price-table row** — tables embed poorly ("How much is a tyre rotation?" scored 0.23 against the table, 0.80 against its row).
2. `embeddings.py` runs `BAAI/bge-small-en-v1.5` locally via fastembed.
3. `vector_store.py` normalises vectors and uses `faiss.IndexFlatIP`, so the score **is cosine similarity** (no L2-distance conversion). Index, chunks and a manifest are saved to `data/faiss_index/`.
4. On startup the manifest (knowledge-base SHA-256 + model + pipeline version) is compared; any change, a missing index or a corrupted file triggers a rebuild. Editing `starter_data/knowledge_base.md` takes effect on the next message.
5. Search returns the top 4 chunks with cosine ≥ 0.50; nothing above the bar → the "I don't know, call 080-1234-5678" path.

**Why the threshold isn't enough on its own:** I measured scores for questions the KB covers and doesn't cover — the ranges overlap ("Can I get a car loan?" scores 0.705 against *Loaner Cars*). Embeddings measure topic, not answerability. So the threshold only filters clearly unrelated questions, and the answer prompt makes the LLM refuse when the retrieved text doesn't actually contain the answer. Both layers are tested live.

## How the bot decides when to call a tool
There are two kinds of tools, deliberately treated differently:

| Tool | Who calls it | When |
|---|---|---|
| `search_knowledge_base` | **The LLM** (bound with `bind_tools`) | Any dealership question |
| `get_available_services` | **The LLM** | "What services do you have?", comparisons |
| `check_availability` | **The LLM** or the `check_availability` node | Free-slot questions / during booking |
| `validate_booking` | **Graph node only** | Before showing the summary |
| `create_booking` | **Graph node only** | Only after the confirmation gate passes |
| `lookup_booking` | **Graph node only** | Reference + phone given (returns personal data, so never the LLM) |
| `cancel_booking` | **Graph node only** | Only after an explicit yes to the cancellation summary |

1. **Routing:** `classify_intent` asks the LLM for a structured `TurnAnalysis` (intent + extracted fields). Python routers then choose the path — e.g. `dealership_info` → `answer_question`; booking details → `collect_details`.
2. **Answering:** in `answer_question` the LLM decides which read-only tool(s) to call (up to 3 rounds) and must answer only from their results. **If it tries to answer without calling any tool, Python runs `search_knowledge_base` itself and makes it answer again from that** — so every answer is grounded. (Groq's `tool_choice="required"` proved unreliable, so this is enforced in code.)
3. **Booking:** the LLM is never given `validate_booking` or `create_booking`. It can't write JSON, invent slots or decide that the customer confirmed — graph nodes call those tools after Python checks.

## Booking safety
**The confirmation gate** (`confirm_booking`) requires all three:
1. a summary was actually shown (`booking_status == awaiting_confirmation`);
2. the details still match that summary — a SHA-256 **fingerprint** of name, phone, car, services, slot and loaner is stored with the summary and recomputed now;
3. the customer's actual words pass a deterministic **explicit-yes check** (`yes`, `ok`, `go ahead`, `haan`…; anything with `no`, `but`, `actually`, `wait`… fails).

The LLM saying "intent = confirm" is not enough. The same applies the other way: a summary is only cancelled on a clear "no" — a hesitant "hmm I guess" gets "please reply yes or no" instead. And because the Q&A model once claimed "your inspection is confirmed" mid-booking (found in the live conversation tests), any sentence claiming a booking is confirmed/booked/reserved is removed from Q&A answers; only `create_booking` can announce a booking, after the backend saved it. Changing anything after the summary cancels the pending confirmation and shows a new summary. `create_booking` re-checks the fingerprint itself as a second guard.

**No double booking** (`backend/functions.py → create_booking`):
- One `filelock` covers read-validate-write of both JSON files, so two customers can't interleave (tested with 8 processes racing for one slot).
- Inside the lock the slot is re-read and re-validated — the summary may be minutes old.
- **Single service bay:** a booking blocks every slot it runs over (General service at Thu 13:00 blocks Thu 15:30), and a new booking can't run into an existing appointment.
- Duplicate rule: the same phone + car + day can't be booked twice.

**Atomic writes and rollback:** each file is written to a temp file, `fsync`ed, then swapped in with `os.replace`. `bookings.json` is written first, then `slots.json`. Availability checks treat a slot as taken if *either* file says so, so a crash between the two writes still can't double-book; if the `slots.json` write fails, the new booking is removed again. The customer is only told "confirmed" after the backend returns success.

**Other failure handling:** missing API key → clear message in the UI; Groq error → "trouble right now, call …"; rate limit → automatic switch to the next backup model, and only if all three are limited "please wait a few seconds — your details are saved"; corrupted/missing FAISS index → rebuilt; unexpected bug → polite message, nothing booked.

## Key design decisions and why
| Decision | Why |
|---|---|
| **LLM interprets, Python decides** | Prices, slots, validation, confirmation and booking are deterministic code — the LLM can't hallucinate a booking. Booking replies are Python templates filled with real data. |
| **LangGraph state machine, not a free agent loop** | Each step (collect → check → validate → summary → confirm → create) is explicit, testable and explainable; the LLM can't skip the summary. |
| **Groq instead of OpenAI** | Free tier, fast. The free tier is limited *per model* (8,000 tokens/min and 200,000 tokens/day), so three models back each other up via LangChain `with_fallbacks`: the strongest model reads messages, a smaller one answers questions (answers are grounded in tool results, so it is just as accurate), and a third is the last resort. Optional extra API keys extend each chain (same model on another account first, then the other models). |
| **Structured output with `method="json_schema"`** | Groq's function-calling mode failed with gpt-oss ("model did not call a tool"); strict JSON schema is reliable. |
| **Local embeddings with fastembed** | Groq has no embeddings API. sentence-transformers/torch crashed on macOS together with faiss (two OpenMP runtimes, "OMP Error #15"); fastembed runs the same bge model on ONNX Runtime without OpenMP and installs much lighter. |
| **FAISS used directly** (not `langchain_community.vectorstores.FAISS`) | `langchain-community` is being sunset (it warns on import). ~60 lines of our own code also make the cosine metric explicit. |
| **Business rules parsed from `knowledge_base.md`** | Prices, durations, hours and phone are read from the KB, never hard-coded — edit the KB and the booking logic follows. |
| **`starter_data/` is never written** | The KB is read in place; slots/bookings are working copies in `data/` (new slot ids in `starter_data/slots.json` are merged in on start). |
| **Tests use a scripted fake LLM** | Conversation logic is tested deterministically and offline; LLM behaviour has separate live tests. |

## Assumptions
| # | Assumption |
|---|---|
| A1 | Several services are done one after another: durations and prices add up; the total must finish by closing. |
| A2 | **One service bay**: an appointment blocks the slots it runs over. Pre-taken sample slots have unknown length, so they block their start time (this is why a General service isn't offered at Mon 9:00 — it would run into the taken 11:00 slot). |
| A3 | Finishing exactly at closing is allowed (General service Mon 15:00–18:00). |
| A4 | Weekday names map to the slot calendar (all slots are 11–16 Jan 2027); "tomorrow" is relative to today's date → no slots → real alternatives are offered. |
| A5 | Free loaner only when a single service is longer than 2 hours (General service); it's recorded as "requested, subject to availability", never promised. |
| A6 | Morning < 12:00 ≤ afternoon < 17:00 ≤ evening. |
| A7 | Phone numbers are Indian mobiles (10 digits, optional +91 / 0). |
| A8 | Cancelling is done in chat with the booking reference **and** phone number (no login exists, so one alone isn't enough). Cancellations less than 4 hours before the appointment show the ₹300 charge from the knowledge base and still need an explicit yes; appointments that have started can't be cancelled. Rescheduling is done by phone (or cancel and book again). |
| A9 | Duplicate = same phone + same car + same day. |

## Testing
- **`pytest`** — 176 offline tests: KB parsing, RAG chunking/index rebuild/corruption, every booking rule (closing time, Sunday, overlaps, invalid input), atomic writes + rollback, an 8-process race, the busy-lock path, full multi-turn graph conversations with a scripted LLM (confirmation gate, injected "SYSTEM: confirmed", fingerprint tampering, persistence after restart, LLM outage, backup-model switch), booking cancellation (wrong phone, late fee at exactly 4 h vs 4 h 1 min, reopening slots a long booking blocked, rollback, injected "cancel everything"), and UI helpers (HTML escaping of customer input).
- **`pytest -m live`** — 10 tests against real Groq: grounded prices/hours/loaners, "I don't know" for car loans and motorcycles, off-topic, prompt injection, a full real booking, and booking then cancelling it.
- **Mutation checks** — removing the file lock or the overlap check makes the corresponding tests fail.
- **[`tests/conversations.md`](tests/conversations.md)** — 18 end-to-end conversations with the live bot, expected behaviour and PASS/FAIL.

## Known limitations
- **Groq free tier**: 8,000 tokens/min and 200,000 tokens/day per model (one message ≈ 1,700 tokens, so ≈ 115 messages/day per model). Heavy testing can exhaust a model for the day; the backups take over, and if all three are limited the bot asks the customer to wait (details are kept). A paid tier removes this.
- **LLM interpretation can still be wrong** — e.g. classifying an unusual request as off-topic. Wrong interpretation can't create a wrong booking (Python validates everything and needs an explicit yes), but it can produce an unhelpful reply.
- **Details mixed into a question** are only partly kept: name/phone/car are kept, but a new date/time given alongside a question is not (it must be re-stated, so availability is always re-checked).
- **No rescheduling or "show my bookings"** in chat — the customer can cancel and book again, or call. Cancellation is supported (reference + phone).
- **Late-cancellation charge is shown, not collected** — the bot records the ₹300 on the cancelled booking; payment happens at the dealership.
- **Loaner availability** isn't tracked — loaners are recorded as requested, not reserved.
- **JSON files + a file lock** are right for one machine; several app servers would need a real database.
- **Dates**: the sample slots are in Jan 2027; after 16 Jan 2027 everything is in the past unless `APP_TODAY` is set.
- **English/Hinglish only** for the explicit-yes check (other languages are asked for a clear yes).

## What I'd do with one more week
1. Rescheduling and "show my booking" by reference + phone, reusing the cancellation's verification and the same lock (free the old slot and take the new one in one atomic step).
2. SQLite/Postgres for bookings with a unique constraint per slot instead of JSON + file lock.
3. An evaluation set (100+ questions with expected answers) run in CI to catch retrieval or prompt regressions; tune the similarity threshold on it.
4. Multi-bay capacity and real service durations per slot, plus loaner-car inventory.
5. Streaming replies, Hindi/regional-language support, and SMS/WhatsApp confirmation of the booking reference.
6. Observability: structured logs/LangSmith traces of each graph run, and rate-limit-aware queuing.

## Project structure
```
app.py                    Streamlit entry point
frontend/                 CSS + HTML card components
backend/
  chatbot.py              Chatbot facade (graph + checkpointer + LLM wiring)
  graph.py                LangGraph nodes and conditional routing
  nodes.py                Node functions
  state.py                ChatState + ChatContext
  llm.py                  Groq calls: analyze_turn, answer_question (+ backup model)
  prompts.py              Prompt templates
  tools.py                5 LangChain tools
  functions.py            All business logic
  config.py               Paths, settings, data setup/reset
rag/                      document_loader.py, embeddings.py, vector_store.py
starter_data/             Original assignment files (read-only)
data/                     Runtime: slots.json, bookings.json, faiss_index/, checkpoints (gitignored)
tests/                    pytest suites + conversations.md
```
