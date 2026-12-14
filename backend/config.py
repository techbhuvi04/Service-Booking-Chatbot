"""Central configuration: file paths and environment settings.

Every other module imports paths/settings from here, so there is exactly one
place to change them. Importing this module never fails because of a missing
API key — only `require_groq_api_key()` does — so offline tests still run.
"""

import json
import os
import shutil
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Original assignment files: read-only, never modified by the app.
STARTER_DATA_DIR = PROJECT_ROOT / "starter_data"

# The knowledge base is only ever READ, so the app uses the original file directly:
# editing it takes effect on the next message (the FAISS index rebuilds itself).
KNOWLEDGE_BASE_PATH = STARTER_DATA_DIR / "knowledge_base.md"

# Runtime files the app writes (gitignored).
DATA_DIR = PROJECT_ROOT / "data"
SLOTS_PATH = DATA_DIR / "slots.json"
BOOKINGS_PATH = DATA_DIR / "bookings.json"
BOOKINGS_LOCK_PATH = DATA_DIR / "bookings.lock"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"
CHECKPOINT_DB_PATH = DATA_DIR / "checkpoints.sqlite"


@dataclass(frozen=True)
class DataPaths:
    """The files the booking logic reads/writes. Tests pass temporary copies."""

    knowledge_base: Path
    slots: Path
    bookings: Path
    lock: Path


def default_data_paths() -> DataPaths:
    return DataPaths(KNOWLEDGE_BASE_PATH, SLOTS_PATH, BOOKINGS_PATH, BOOKINGS_LOCK_PATH)

# Fallback contact number, used only if the knowledge base cannot be read.
DEALERSHIP_PHONE_FALLBACK = "080-1234-5678"


class MissingAPIKeyError(RuntimeError):
    """Raised when a Groq LLM call is attempted without GROQ_API_KEY."""


@dataclass(frozen=True)
class Settings:
    llm_model: str  # understands each message (intent + booking details)
    answer_model: str  # answers dealership questions with tools
    backup_model: str  # last-resort backup for both (its own rate-limit budget)
    embedding_model: str
    rag_top_k: int
    rag_min_similarity: float  # cosine similarity in [0, 1]


def get_settings() -> Settings:
    """Read settings from the environment (with safe defaults)."""
    return Settings(
        llm_model=os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b",
        answer_model=os.getenv("GROQ_ANSWER_MODEL") or "openai/gpt-oss-20b",
        backup_model=os.getenv("GROQ_BACKUP_MODEL") or "qwen/qwen3.8-27b",
        embedding_model=os.getenv("EMBEDDING_MODEL") or "BAAI/bge-small-en-v1.5",
        rag_top_k=int(os.getenv("RAG_TOP_K") or 4),
        rag_min_similarity=float(os.getenv("RAG_MIN_SIMILARITY") or 0.50),
    )


def get_today() -> date:
    """Today's date, overridable with APP_TODAY=YYYY-MM-DD.

    The sample slots are all in January 2027; the override lets demos and
    tests behave the same whatever the real date is.
    """
    override = os.getenv("APP_TODAY", "").strip()
    return date.fromisoformat(override) if override else date.today()


def get_groq_api_keys() -> list[str]:
    """All configured Groq keys, in order: GROQ_API_KEY, GROQ_API_KEY_2, GROQ_API_KEY_3, ...

    Extra keys (other Groq accounts) are only used when earlier ones hit a rate limit.
    """
    require_groq_api_key()
    keys = []
    for name in ["GROQ_API_KEY", *(f"GROQ_API_KEY_{n}" for n in range(2, 10))]:
        key = os.getenv(name, "").strip()
        if key and key not in keys:
            keys.append(key)
    return keys


def require_groq_api_key() -> str:
    """Return the API key, or raise a clear error telling the user how to fix it."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise MissingAPIKeyError(
            "GROQ_API_KEY is not set. Locally: copy .env.example to .env and add your key. "
            "On Streamlit Cloud: add it in App settings → Secrets."
        )
    return key


def ensure_data_files() -> None:
    """Prepare data/slots.json and data/bookings.json at startup.

    - First run: copy slots from starter_data/.
    - Later runs: keep the working copy (bookings marked slots as taken), but add
      any NEW slot ids that were added to starter_data/slots.json since. Existing
      slots are never changed, so a taken slot is never reopened by accident.
    """
    DATA_DIR.mkdir(exist_ok=True)
    starter_slots = json.loads((STARTER_DATA_DIR / "slots.json").read_text(encoding="utf-8"))
    if not SLOTS_PATH.exists():
        shutil.copyfile(STARTER_DATA_DIR / "slots.json", SLOTS_PATH)
    else:
        working = json.loads(SLOTS_PATH.read_text(encoding="utf-8"))
        known_ids = {slot["id"] for slot in working["slots"]}
        new_slots = [slot for slot in starter_slots["slots"] if slot["id"] not in known_ids]
        if new_slots:
            working["slots"] += new_slots
            SLOTS_PATH.write_text(json.dumps(working, indent=2), encoding="utf-8")
    if not BOOKINGS_PATH.exists():
        BOOKINGS_PATH.write_text('{"bookings": []}\n', encoding="utf-8")


def reset_data_files() -> None:
    """Restore slots and bookings to the original starter state (for demos)."""
    for path in (SLOTS_PATH, BOOKINGS_PATH):
        path.unlink(missing_ok=True)
    ensure_data_files()


if __name__ == "__main__":
    # `python -m backend.config` → reset slots/bookings to the starter data.
    reset_data_files()
    print(f"Reset {SLOTS_PATH.name} and {BOOKINGS_PATH.name} from starter_data/.")
