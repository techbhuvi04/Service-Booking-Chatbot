"""Shared fixtures: isolated data files and a scripted fake LLM."""

import shutil

import pytest

from backend import config, tools
from backend.llm import LLMUnavailableError, TurnAnalysis
from backend.state import ChatContext

TEST_TODAY = "2026-12-13"


@pytest.fixture
def isolated_data(tmp_path, monkeypatch):
    """Point the whole app at temporary copies of the data files."""
    data = tmp_path / "data"
    data.mkdir()
    shutil.copyfile(config.STARTER_DATA_DIR / "knowledge_base.md", data / "knowledge_base.md")
    shutil.copyfile(config.STARTER_DATA_DIR / "slots.json", data / "slots.json")
    (data / "bookings.json").write_text('{"bookings": []}')
    for name, path in {
        "DATA_DIR": data,
        "KNOWLEDGE_BASE_PATH": data / "knowledge_base.md",
        "SLOTS_PATH": data / "slots.json",
        "BOOKINGS_PATH": data / "bookings.json",
        "BOOKINGS_LOCK_PATH": data / "bookings.lock",
        "FAISS_INDEX_DIR": data / "faiss_index",
        "CHECKPOINT_DB_PATH": data / "checkpoints.sqlite",
    }.items():
        monkeypatch.setattr(config, name, path)
    monkeypatch.setenv("APP_TODAY", TEST_TODAY)
    tools._load_index.cache_clear()
    yield data
    tools._load_index.cache_clear()


def analysis(intent: str, **fields) -> TurnAnalysis:
    """Build a TurnAnalysis with every unspecified field set to None."""
    empty = {name: None for name in TurnAnalysis.model_fields if name != "intent"}
    return TurnAnalysis(intent=intent, **{**empty, **fields})


class ScriptedLLM:
    """Fake LLM: maps each customer message to a fixed analysis / answer.

    This makes graph tests deterministic and offline. They test OUR logic
    (routing, validation, confirmation gate), not the model.
    """

    def __init__(self, script: dict[str, TurnAnalysis], answers: dict[str, str] | None = None):
        self.script = script
        self.answers = answers or {}
        self.fail = False

    def analyze(self, history, draft, stage, today) -> TurnAnalysis:
        if self.fail:
            raise LLMUnavailableError("simulated outage")
        return self.script[history[-1].content]

    def answer(self, history, today) -> str:
        if self.fail:
            raise LLMUnavailableError("simulated outage")
        return self.answers.get(history[-1].content, "I don't have that information.")

    def context(self) -> ChatContext:
        return ChatContext(analyze=self.analyze, answer=self.answer, today=None)
