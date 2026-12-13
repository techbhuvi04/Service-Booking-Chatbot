"""Backup-model behaviour of backend/llm.py, tested offline with fake models.

The fakes only implement the two methods llm.py uses on a chat model:
with_structured_output (analysis) and bind_tools (answers). Each returns a
LangChain Runnable, so the real `with_fallbacks` logic is what gets tested.
"""

from datetime import date

import groq
import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from backend.llm import LLMUnavailableError, analyze_turn, answer_question
from tests.conftest import analysis

TODAY = date(2026, 12, 13)


def rate_limit_error() -> groq.RateLimitError:
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com"))
    return groq.RateLimitError("rate limit reached", response=response, body=None)


class FakeModel:
    """Stands in for ChatGroq. `reply` is returned, or raised if it's an exception."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def _respond(self, _input):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    def with_structured_output(self, schema, method):
        return RunnableLambda(self._respond)

    def bind_tools(self, tools):
        return RunnableLambda(self._respond)


def test_analysis_switches_to_the_backup_model_on_rate_limit(isolated_data):
    primary = FakeModel(rate_limit_error())
    backup = FakeModel(analysis("greeting"))

    result = analyze_turn(primary, [backup], [HumanMessage("hi")], {}, "idle", TODAY)

    assert result.intent == "greeting"
    assert primary.calls == 1 and backup.calls == 1


def test_answer_switches_to_the_backup_model_on_rate_limit(isolated_data):
    primary = FakeModel(rate_limit_error())
    backup = FakeModel(AIMessage("A tyre rotation costs ₹1,200."))

    answer = answer_question(primary, [backup], [HumanMessage("How much is a tyre rotation?")], TODAY)

    assert answer == "A tyre rotation costs ₹1,200."
    assert backup.calls >= 1


def test_both_models_rate_limited_is_reported_as_rate_limit(isolated_data):
    with pytest.raises(LLMUnavailableError) as raised:
        analyze_turn(FakeModel(rate_limit_error()), [FakeModel(rate_limit_error())],
                     [HumanMessage("hi")], {}, "idle", TODAY)
    assert raised.value.rate_limited


def test_answer_without_a_tool_call_is_grounded_by_python(isolated_data):
    """The model answers from memory first; Python runs the KB search and asks again."""
    model = FakeModel(AIMessage("Answer"))

    answer_question(model, [], [HumanMessage("Can I get a loaner car?")], TODAY)

    assert model.calls == 2  # 1st reply discarded (no tool used), 2nd after the forced KB search


def test_second_backup_is_used_when_the_first_is_also_limited(isolated_data):
    first, second = FakeModel(rate_limit_error()), FakeModel(analysis("greeting"))
    result = analyze_turn(FakeModel(rate_limit_error()), [first, second], [HumanMessage("hi")], {}, "idle", TODAY)
    assert result.intent == "greeting" and first.calls == 1 and second.calls == 1
