"""The only module that calls the LLM API (Gemini through google-genai).

Exposes ``LLM.generate_json``, ``LLM.generate_text`` and ``LLM.embed``. Swapping
providers changes only this file. Calls are sequential, at temperature 0, with
exponential backoff on rate limits and server errors (D21).
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

log = logging.getLogger(__name__)

RETRY_CODES = {429, 500, 503}
BACKOFF_SECONDS = (2, 4, 8, 16, 32)
EMBED_BATCH = 100
DEFAULT_MODEL = "gemini-3.6-flash"
DEFAULT_EMBED_MODEL = "gemini-embedding-001"

T = TypeVar("T")


@dataclass(frozen=True)
class Usage:
    """Token and call counts for one or more LLM calls."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(self.calls + other.calls, self.input_tokens + other.input_tokens,
                     self.output_tokens + other.output_tokens)


class LLMError(RuntimeError):
    """An LLM call failed for good. ``code`` is the HTTP status when known."""

    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


def _usage(response: Any) -> Usage:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return Usage(calls=1)
    output = (meta.candidates_token_count or 0) + (getattr(meta, "thoughts_token_count", None) or 0)
    return Usage(calls=1, input_tokens=meta.prompt_token_count or 0, output_tokens=output)


class LLM:
    """Gemini client wrapper. Holds no state beyond its configuration."""

    def __init__(self, api_key: str, model: str, embed_model: str,
                 sleep: Callable[[float], None] = time.sleep, client: Any = None) -> None:
        self.model = model
        self.embed_model = embed_model
        self._sleep = sleep
        self._client = client or genai.Client(api_key=api_key)

    @classmethod
    def from_env(cls) -> LLM:
        """Build from GEMINI_API_KEY, GEMINI_MODEL and GEMINI_EMBED_MODEL in the environment or .env."""
        load_dotenv()
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise LLMError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        return cls(key, os.environ.get("GEMINI_MODEL", DEFAULT_MODEL),
                   os.environ.get("GEMINI_EMBED_MODEL", DEFAULT_EMBED_MODEL))

    def _with_retry(self, call: Callable[[], T]) -> T:
        for attempt in range(len(BACKOFF_SECONDS) + 1):
            try:
                return call()
            except errors.APIError as exc:
                if exc.code not in RETRY_CODES or attempt == len(BACKOFF_SECONDS):
                    raise LLMError(f"Gemini API error {exc.code}: {exc.message}", exc.code) from exc
                wait = BACKOFF_SECONDS[attempt]
                log.warning("Gemini API returned %s; retrying in %ss.", exc.code, wait)
                self._sleep(wait)
        raise AssertionError("unreachable")

    def generate_json(self, prompt: str, schema: dict[str, Any]) -> tuple[str, Usage]:
        """Return the model's JSON text for ``prompt``, constrained to the JSON Schema ``schema``."""
        config = types.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                             response_json_schema=schema)
        response = self._with_retry(lambda: self._client.models.generate_content(
            model=self.model, contents=prompt, config=config))
        return response.text or "", _usage(response)

    def generate_text(self, prompt: str) -> tuple[str, Usage]:
        """Return plain text for ``prompt``."""
        config = types.GenerateContentConfig(temperature=0)
        response = self._with_retry(lambda: self._client.models.generate_content(
            model=self.model, contents=prompt, config=config))
        return response.text or "", _usage(response)

    def embed(self, texts: list[str], task: Literal["document", "query"] = "document"
              ) -> tuple[np.ndarray, Usage]:
        """Embed texts as a (len(texts), dim) float32 array."""
        task_type = "RETRIEVAL_DOCUMENT" if task == "document" else "RETRIEVAL_QUERY"
        config = types.EmbedContentConfig(task_type=task_type)
        vectors: list[list[float]] = []
        usage = Usage()
        for start in range(0, len(texts), EMBED_BATCH):
            batch = texts[start:start + EMBED_BATCH]
            result = self._with_retry(lambda: self._client.models.embed_content(
                model=self.embed_model, contents=batch, config=config))
            vectors.extend(e.values for e in result.embeddings)
            usage = usage + Usage(calls=1)
        return np.asarray(vectors, dtype=np.float32), usage
