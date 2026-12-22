"""A scripted stand-in for src.llm.LLM, so pipeline logic can be tested without the API."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np

from src.llm import Usage


class FakeLLM:
    """Returns queued responses in order. A response may be a str, a JSON-able object,
    an Exception (raised), or a callable taking the prompt."""

    model = "fake-model"
    embed_model = "fake-embed"

    def __init__(self, responses: list[Any] | None = None,
                 embed_fn: Callable[[list[str]], np.ndarray] | None = None) -> None:
        self.responses = list(responses or [])
        self.prompts: list[str] = []
        self.schemas: list[dict] = []
        self.embed_fn = embed_fn

    def _next(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.responses:
            raise AssertionError("FakeLLM ran out of responses")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            item = item(prompt)
        return item if isinstance(item, str) else json.dumps(item)

    def generate_json(self, prompt: str, schema: dict) -> tuple[str, Usage]:
        self.schemas.append(schema)
        return self._next(prompt), Usage(1, 100, 10)

    def generate_text(self, prompt: str) -> tuple[str, Usage]:
        return self._next(prompt), Usage(1, 100, 10)

    def embed(self, texts: list[str], task: str = "document") -> tuple[np.ndarray, Usage]:
        if self.embed_fn is None:
            raise AssertionError("FakeLLM has no embed_fn")
        return self.embed_fn(texts), Usage(calls=1)
