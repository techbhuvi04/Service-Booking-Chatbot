<div align="center">

# Greenfield Motors · Service Booking Chatbot

**Ask about services. Check real slots. Book — or cancel — a service appointment, safely.**

An AI assistant for a car dealership's service department that answers **only** from the dealership's knowledge base and never books without an explicit "yes".

![Python](https://img.shields.io/badge/Python-3.12-0B1F3A?logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-2563EB?logo=streamlit&logoColor=white) ![LangGraph](https://img.shields.io/badge/Workflow-LangGraph-0B1F3A) ![LangChain](https://img.shields.io/badge/Tools-LangChain-2563EB) ![Groq](https://img.shields.io/badge/LLM-Groq-0B1F3A) ![FAISS](https://img.shields.io/badge/RAG-FAISS-2563EB) ![Tests](https://img.shields.io/badge/tests-177%20offline%20%2B%2010%20live-127A4B)


### LIVE DEMO - https://bookingchatbot.streamlit.app/?c=105009549acd4bcea873ad1ac34ebd39
<img src="frontend/Sample2.jpeg" alt="Booking summary card, the customer's explicit yes, and the confirmation card with reference GM-FFG35L" width="100%">

<sub>Every detail in a summary card · saved only after an explicit <b>yes</b> · then a booking reference</sub>

</div>

<table>
<tr>
<td width="50%" align="center"><b>Book step by step</b></td>
<td width="50%" align="center"><b>Cancel safely</b></td>
</tr>
<tr>
<td><img src="frontend/Sample1.jpeg" alt="Choosing a service, picking a real free slot, and giving details one question at a time"></td>
<td><img src="frontend/Cancellation.png" alt="Cancelling a booking with reference and phone number, then confirming"></td>
</tr>
<tr>
<td>Prices come from the knowledge base; only real free slots are offered; one question at a time.</td>
<td>Reference <b>and</b> phone must match. The slot is freed for other customers.</td>
</tr>
</table>

## What it does

| Feature | What happens |
|---|---|
| **Answers honestly** | Hours, prices, loaners, payment, policies — retrieved from `knowledge_base.md`. Not there? *"I don't know — call 080-1234-5678."* Never guessed. |
| **Checks real availability** | "Earliest oil change?", "Anything free Thursday afternoon?", "What about Friday?" — straight from `slots.json`. |
| **Books through a tool call** | Collects service, slot, name, phone and car one at a time, shows a summary, books only on an explicit **yes**, saves to `bookings.json` and marks the slot taken. |
| **Cancels safely** | "Cancel my booking GM-7K2QX9" → verifies reference **and** phone, shows any ₹300 late charge (from the knowledge base), cancels only on **yes**. |
| **Holds a real conversation** | Remembers context, handles "actually, make it 2 PM", declines off-topic requests, resists prompt injection. |
| **Never double-books** | File lock + atomic writes, closing-time and overlap checks, rollback on failure — tested with 8 processes racing for one slot. |

## Quick start

**You need:** Python 3.12 and a free Groq API key from [console.groq.com/keys](https://console.groq.com/keys).

```bash
git clone https://github.com/techbhuvi04/Service-Booking-Chatbot.git
cd Service-Booking-Chatbot
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # paste your key after GROQ_API_KEY=
streamlit run app.py          # opens http://localhost:8501
```

The first start downloads the embedding model (~130 MB) and builds the search index — about 30 seconds, once.

| Command | What it does |
|---|---|
| `python -m backend.config` | Reset slots and bookings to the original data (before a demo) |
| `pytest` | 177 offline tests — no API key needed, ~5 s |
| `pytest -m live` | 10 tests against the real Groq API |
| `python -m backend.graph` | Print the workflow as a Mermaid diagram |

<details>
<summary><b>Environment variables</b></summary>

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | Required |
| `GROQ_API_KEY_2`, `_3`… | — | Optional extra accounts, used only when earlier keys hit a rate limit |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Understands each message (intent + booking details) |
| `GROQ_ANSWER_MODEL` | `openai/gpt-oss-20b` | Answers dealership questions with tools |
| `GROQ_BACKUP_MODEL` | `qwen/qwen3.8-27b` | Last-resort backup; the three models back each other up |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model (changing it rebuilds the index) |
| `RAG_TOP_K` / `RAG_MIN_SIMILARITY` | `4` / `0.50` | Retrieval size and cosine-similarity cut-off |
| `APP_TODAY` | real date | Pretend today is `YYYY-MM-DD` (the sample slots are all in Jan 2027) |

</details>

---

## How it works

> **The LLM understands the customer. Python makes every booking decision.**

![Architecture: Streamlit UI → LangGraph workflow → Groq LLM and read-only tools; booking tools are called only by the graph, after an explicit yes](docs/architecture.png)

1. **Every message is one run of a LangGraph workflow** (13 nodes). The UI calls `Chatbot.send(thread_id, text)`; a SQLite checkpointer saves the conversation after each message, so a refresh resumes the chat.
2. **The LLM only interprets.** `classify_intent` asks Groq for structured JSON (intent + any details); plain Python routers pick the next node.
3. **Questions use RAG.** `knowledge_base.md` is split into sections and price-table rows, embedded locally with `bge-small`, and searched with FAISS (cosine similarity). Below 0.50 → "I don't know".
4. **Bookings are deterministic Python.** Availability, validation, the summary, the confirmation gate and the save all happen in code (`backend/functions.py`) — the LLM never writes a file.

<details>
<summary><b>All 13 graph nodes</b></summary>

| Node | Job |
|---|---|
| `classify_intent` | LLM reads the message → intent + booking details (structured JSON) |
| `answer_question` | RAG answer via tool calls; keeps a name/phone/car given in the same message; strips any claim about the booking itself |
| `collect_details` | Merges new details into the booking draft, validating each with Python |
| `check_availability` | Real slots from `slots.json`; selects the slot or lists options |
| `handle_unavailable_slot` | Explains why (taken, closed, after closing, overlap…) and offers real alternatives |
| `validate_booking` | Full backend validation; prepares the summary and its fingerprint |
| `show_summary` | Shows every detail and asks for an explicit yes |
| `confirm_booking` | The confirmation gate (see *Booking safety*) |
| `create_booking` | Calls the `create_booking` tool; handles slot-taken / failure outcomes |
| `collect_cancellation` | Gets reference + phone, verifies both match one booking, shows what will be cancelled and any charge |
| `confirm_cancellation` | Cancellation gate: shown summary + explicit yes; then calls `cancel_booking` |
| `handle_off_topic` | Polite refusal + phone number for other enquiries |
| `generate_response` | Joins the reply and asks the next missing question |

```mermaid
graph TD;
	START([start]) --> classify_intent;
	classify_intent -.-> answer_question;
	classify_intent -.-> check_availability;
	classify_intent -.-> collect_details;
	classify_intent -.-> confirm_booking;
	classify_intent -.-> collect_cancellation;
	classify_intent -.-> confirm_cancellation;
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
	collect_cancellation --> generate_response;
	confirm_cancellation --> generate_response;
	generate_response --> END([end]);
```

</details>

<details>
<summary><b>Retrieval (RAG) in detail</b></summary>

1. `rag/document_loader.py` splits `knowledge_base.md` by `##` headers **plus one chunk per price-table row** — tables embed poorly ("How much is a tyre rotation?" scored 0.23 against the table, 0.80 against its row).
2. `rag/embeddings.py` runs `BAAI/bge-small-en-v1.5` locally via fastembed.
3. `rag/vector_store.py` normalises vectors and uses `faiss.IndexFlatIP`, so the score **is** cosine similarity.
4. A manifest (knowledge-base SHA-256 + model + pipeline version) triggers a rebuild when anything changes or the index is missing/corrupted.
5. Top 4 chunks with cosine ≥ 0.50; nothing above the bar → the "I don't know" path.

**Why the threshold alone isn't enough:** scores for answerable and unanswerable questions overlap ("Can I get a car loan?" scores 0.705 against *Loaner Cars*). So the threshold only drops clearly unrelated questions, and the answer prompt makes the LLM refuse when the retrieved text doesn't contain the answer. Both layers are tested live.

</details>

## How the bot decides when to call a tool

| Tool | Called by | When |
|---|---|---|
| `search_knowledge_base` | **the LLM** | Any dealership question |
| `get_available_services` | **the LLM** | "What services do you have?" |
| `check_availability` | **the LLM** or the graph | Free-slot questions, and during booking |
| `validate_booking` | graph only | Before showing the summary |
| `create_booking` | graph only | Only after the confirmation gate passes |
| `lookup_booking` | graph only | Reference + phone given (returns personal data) |
| `cancel_booking` | graph only | Only after an explicit yes to the cancellation summary |

- **Read-only tools** are bound to the LLM (`bind_tools`); it decides which to call and must answer only from their results. **If it answers without calling a tool, Python runs the knowledge-base search itself and makes it answer again** — so every answer is grounded (Groq's `tool_choice="required"` proved unreliable).
- **Tools that change data or expose personal details are never given to the LLM.** It can't write files, invent slots, or decide that the customer confirmed.

## Booking safety

**A booking is saved only when all three are true** — the LLM saying "confirm" is not enough:

| # | Check | How |
|---|---|---|
| 1 | A summary was shown | `booking_status == awaiting_confirmation` |
| 2 | Details haven't changed since | SHA-256 fingerprint of name, phone, car, services, slot, loaner |
| 3 | The customer said a clear yes | Regex on their actual words (`yes`, `ok`, `go ahead`, `haan`…); `but`, `actually`, `wait` fail |

**Then, inside one file lock:** re-check the slot → write `bookings.json` → write `slots.json` (rolled back if it fails) → show the reference. Each write goes to a temp file, is flushed to disk with `fsync`, then swapped in with `os.replace`. A slot counts as taken if *either* file says so, so even a crash between the two writes can't double-book.

<details>
<summary><b>More safeguards</b></summary>

- **Single service bay:** a booking blocks every slot it runs over (General service at Thu 13:00 blocks Thu 15:30); a new booking can't run into an existing appointment.
- **Duplicates:** the same phone + car + day can't be booked twice.
- **Hesitation isn't a "no":** a summary is only cancelled on a clear no; "hmm I guess" gets "please reply yes or no".
- **No false claims:** any sentence in a Q&A answer claiming a booking is confirmed/booked is removed — found in live testing, now covered by tests.
- **Cancellation** uses the same lock, atomic writes and rollback; it frees exactly the slots the booking held and never reopens slots that were taken in the original data.
- **Failures:** missing API key → clear message; Groq error → "trouble right now, call …"; rate limit → switches to backup models/accounts, then "please wait — your details are saved"; corrupted index → rebuilt; unexpected bug → polite message, nothing booked.

</details>

## Key design decisions and why

| Decision | Why |
|---|---|
| **LLM interprets, Python decides** | Prices, slots, validation, confirmation and booking are deterministic code — the LLM can't hallucinate a booking. Booking replies are templates filled with real data. |
| **LangGraph state machine, not a free agent loop** | Each step is explicit, testable and explainable; the LLM can't skip the summary. |
| **Groq with three models as backups** | Free and fast, but limited *per model* (8,000 tokens/min, 200,000/day). LangChain `with_fallbacks` chains the models (and optional extra accounts) so a limit doesn't stop the conversation. |
| **Structured output via `json_schema`** | Groq's function-calling mode failed with gpt-oss ("model did not call a tool"); strict JSON schema is reliable. |
| **Local embeddings with fastembed** | Groq has no embeddings API; torch + faiss crashed on macOS (two OpenMP runtimes). fastembed runs the same model on ONNX — no crash, much lighter install. |
| **FAISS used directly** | `langchain-community` is being sunset; ~60 lines of our own code also make the cosine metric explicit. |
| **Rules read from `knowledge_base.md`** | Prices, durations, hours, phone and the cancellation policy are parsed, never hard-coded — edit the KB and the logic follows. |
| **Tests with a scripted fake LLM** | Conversation logic is tested deterministically and offline; LLM behaviour has separate live tests. |

<details>
<summary><b>Assumptions</b></summary>

| # | Assumption |
|---|---|
| A1 | Several services run one after another: durations and prices add up; the total must finish by closing. |
| A2 | **One service bay:** an appointment blocks the slots it runs over. Pre-taken sample slots have unknown length, so they block their start time (why a General service isn't offered at Mon 9:00 — it would run into the taken 11:00 slot). |
| A3 | Finishing exactly at closing is allowed (General service Mon 15:00–18:00). |
| A4 | Weekday names map to the slot calendar (11–16 Jan 2027); "tomorrow" is relative to today → no slots → real alternatives. |
| A5 | Free loaner only when a single service is longer than 2 hours; recorded as "requested, subject to availability", never promised. |
| A6 | Morning < 12:00 ≤ afternoon < 17:00 ≤ evening. |
| A7 | Phone numbers are Indian mobiles (10 digits, optional +91 / 0). |
| A8 | Cancelling needs the reference **and** phone (no login exists). Within 4 hours the ₹300 charge is shown and still needs a yes; started appointments can't be cancelled. Rescheduling is by phone. |
| A9 | Duplicate = same phone + same car + same day. |

</details>

## Testing

| Layer | What it covers |
|---|---|
| **177 offline tests** | Knowledge-base parsing, RAG and index rebuilds, every booking rule, atomic writes and rollback, an 8-process race, full multi-turn conversations with a scripted LLM (confirmation gate, prompt injection, tampering, restart, outages, backup models), cancellation, and HTML escaping. |
| **10 live tests** | Real Groq: grounded answers, "I don't know" for car loans and motorcycles, off-topic, prompt injection, a real booking, and booking then cancelling. |
| **18 / 18 conversations** | End-to-end runs with the live bot, with expected behaviour and PASS/FAIL — see [`tests/conversations.md`](tests/conversations.md). |
| **Mutation checks** | Removing the file lock, the overlap check or the phone check makes the matching tests fail. |

## Known limitations

- **Groq free tier:** about 115 messages per day per model. Backups take over; if all are limited, the bot asks the customer to wait.
- **The LLM can misread a message** — it can't cause a wrong booking (Python validates everything and needs a yes), but it can give an unhelpful reply.
- **Details mixed into a question:** name/phone/car are kept; a new date/time must be re-stated.
- **No rescheduling or "show my bookings"** in chat — cancel and book again, or call.
- **The late-cancellation charge is shown and recorded, not collected.**
- **Loaner cars aren't tracked** — recorded as requested, not reserved.
- **JSON files + a file lock** suit one machine; several servers would need a database.
- **Sample slots are in Jan 2027** — after 16 Jan 2027 they're in the past unless `APP_TODAY` is set.

## What I'd do with one more week

1. **Rescheduling and "show my booking"** with the same reference + phone check, moving a booking in one atomic step.
2. **A real database** (SQLite/Postgres) with a unique constraint per slot.
3. **An evaluation set** of 100+ questions run in CI to catch retrieval and prompt regressions.
4. **Multi-bay capacity**, per-slot durations, and loaner-car inventory.
5. **Streaming replies, Hindi support**, and SMS/WhatsApp confirmation of the reference.
6. **Observability:** traces of every graph run and rate-limit-aware queuing.

<details>
<summary><b>Project structure</b></summary>

```
app.py                  Streamlit entry point
frontend/               CSS, HTML cards, screenshots
backend/
  chatbot.py            Chatbot facade (graph + checkpointer + LLM wiring)
  graph.py              LangGraph nodes and routing
  nodes.py              Node functions
  state.py              ChatState + ChatContext
  llm.py                Groq calls with backup models
  prompts.py            Prompt templates
  tools.py              7 LangChain tools
  functions.py          All business logic
  config.py             Paths, settings, data setup/reset
rag/                    document_loader.py, embeddings.py, vector_store.py
starter_data/           Original assignment files (read-only)
data/                   Runtime: slots, bookings, index, checkpoints (gitignored)
docs/                   Architecture diagram
tests/                  pytest suites + conversations.md
```

</details>
