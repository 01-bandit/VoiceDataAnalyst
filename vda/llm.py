"""Thin wrapper around the Gemini API so the rest of the code can be tested with a fake."""
from __future__ import annotations

import json
import re
from typing import Iterator, Protocol

from .config import settings


class LLM(Protocol):
    def json(self, prompt: str, system: str = "") -> dict: ...
    def stream(self, prompt: str, system: str = "") -> Iterator[str]: ...
    def embed(self, texts: list[str]) -> list[list[float]] | None: ...


def parse_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0) if m else text)


class GeminiLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        from google import genai
        from google.genai import types

        key = api_key or settings.gemini_api_key
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.types = types
        self.client = genai.Client(api_key=key)
        self.model = model or settings.gemini_model
        self._thinking_ok = True

    def _config(self, system: str, json_mode: bool):
        kw = dict(temperature=0, system_instruction=system or None)
        if json_mode:
            kw["response_mime_type"] = "application/json"
        if self._thinking_ok:
            # Low latency matters more than deep reasoning here.
            kw["thinking_config"] = self.types.ThinkingConfig(thinking_budget=0)
        return self.types.GenerateContentConfig(**kw)

    def _call(self, fn, prompt, system, json_mode):
        try:
            return fn(model=self.model, contents=prompt, config=self._config(system, json_mode))
        except Exception as e:
            if self._thinking_ok and "thinking" in str(e).lower():
                self._thinking_ok = False  # model does not accept a zero budget
                return fn(model=self.model, contents=prompt, config=self._config(system, json_mode))
            raise

    def json(self, prompt: str, system: str = "") -> dict:
        r = self._call(self.client.models.generate_content, prompt, system, True)
        return parse_json(r.text or "{}")

    def stream(self, prompt: str, system: str = "") -> Iterator[str]:
        for chunk in self._call(self.client.models.generate_content_stream, prompt, system, False):
            if chunk.text:
                yield chunk.text

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        try:
            out = []
            for i in range(0, len(texts), 100):
                r = self.client.models.embed_content(model=settings.gemini_embed_model, contents=texts[i:i + 100])
                out += [e.values for e in r.embeddings]
            return out
        except Exception:
            return None  # retrieval falls back to lexical scoring
