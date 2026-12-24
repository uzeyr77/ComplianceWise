"""Tests for the retry and usage handling in src.llm (no network)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.genai import errors

from src.llm import BACKOFF_SECONDS, LLM, LLMError


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.configs = []

    def generate_content(self, model, contents, config):
        self.configs.append(config)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_llm(outcomes):
    sleeps: list[float] = []
    client = SimpleNamespace(models=FakeModels(outcomes))
    return LLM("key", "m", "e", sleep=sleeps.append, client=client), sleeps, client


def api_error(code):
    return errors.APIError(code, {"error": {"code": code, "message": "x", "status": "S"}})


def response(text="{}"):
    meta = SimpleNamespace(prompt_token_count=50, candidates_token_count=7, thoughts_token_count=3)
    return SimpleNamespace(text=text, usage_metadata=meta)


def test_retries_rate_limit_then_succeeds():
    llm, sleeps, client = make_llm([api_error(429), api_error(503), response('{"a": 1}')])
    text, usage = llm.generate_json("p", {"type": "object"})
    assert text == '{"a": 1}'
    assert sleeps == [2, 4]
    assert (usage.calls, usage.input_tokens, usage.output_tokens) == (1, 50, 10)
    assert client.models.configs[0].temperature == 0


def test_gives_up_after_five_retries():
    llm, sleeps, _ = make_llm([api_error(429)] * 6)
    with pytest.raises(LLMError) as exc:
        llm.generate_text("p")
    assert exc.value.code == 429
    assert sleeps == list(BACKOFF_SECONDS)


def test_client_errors_are_not_retried():
    llm, sleeps, _ = make_llm([api_error(400)])
    with pytest.raises(LLMError) as exc:
        llm.generate_json("p", {})
    assert exc.value.code == 400 and sleeps == []


class TransportError(Exception):
    """Stands in for the SDK transport library's base network error."""


class ReadError(TransportError):
    pass


def test_network_errors_and_504_are_retried():
    llm, sleeps, _ = make_llm([ReadError("connection aborted"), api_error(504), response()])
    llm.generate_text("p")
    assert sleeps == [2, 4]


def test_network_error_gives_llm_error_after_retries():
    llm, sleeps, _ = make_llm([ReadError("x")] * 6)
    with pytest.raises(LLMError, match="Network error"):
        llm.generate_text("p")
    assert len(sleeps) == 5


def test_daily_quota_fails_fast_with_clear_message():
    daily = errors.APIError(429, {"error": {"code": 429, "message": "Quota exceeded", "status": "R",
                                            "details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}})
    llm, sleeps, _ = make_llm([daily])
    with pytest.raises(LLMError, match="Daily Gemini quota"):
        llm.generate_text("p")
    assert sleeps == []


def test_other_exceptions_are_not_retried():
    llm, sleeps, _ = make_llm([KeyError("bug")])
    with pytest.raises(KeyError):
        llm.generate_text("p")
    assert sleeps == []


def test_thinking_level_is_passed_when_set():
    llm, _, client = make_llm([response()])
    llm.thinking_level = "low"
    llm.generate_text("p")
    assert client.models.configs[0].thinking_config.thinking_level.value.lower() == "low"


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("src.llm.load_dotenv", lambda: None)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        LLM.from_env()
