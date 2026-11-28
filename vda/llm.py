"""Thin wrapper around the Gemini API so the rest of the code can be tested with a fake."""
from __future__ import annotations

import json
import re
import time
from typing import Iterator, Protocol

from .config import settings
from .log import log


class LLM(Protocol):
    def json(self, prompt: str, system: str = "") -> dict: ...
    def stream(self, prompt: str, system: str = "") -> Iterator[str]: ...
    def embed(self, texts: list[str]) -> list[list[float]] | None: ...


def parse_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0) if m else text)


class LLMUnavailable(RuntimeError):
    """Every model we tried was overloaded (Google 503 / 429)."""

    def __init__(self, tried: list[str]):
        self.tried = tried
        super().__init__("Gemini is overloaded right now (tried " + ", ".join(tried) + "). "
                         "Please ask again in a few seconds.")


class GeminiLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        from google import genai
        from google.genai import types

        key = api_key or settings.gemini_api_key
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.types = types
        # One quick retry inside the SDK; on top of that we fall back across models (see _call).
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(
            timeout=30_000,
            retry_options=types.HttpRetryOptions(attempts=2, initial_delay=0.5, max_delay=2,
                                                 http_status_codes=[429, 500, 502, 503, 504])))
        self.fallbacks: list[str] = []
        self.model = self._resolve_model(model or settings.gemini_model)
        self._thinking_ok = True
        log.info("LLM model=%s fallbacks=%s", self.model, self.fallbacks[:3])

    def _resolve_model(self, wanted: str) -> str:
        """Use GEMINI_MODEL if this key can use it; otherwise pick the best Flash model available.

        Model names change often, so "auto" (or a name the key cannot use) falls back to
        listing the models and choosing, instead of failing with a 404. The other Flash
        models are kept, in order, as fallbacks for when Google is overloaded.
        """
        wanted = wanted.removeprefix("models/")
        try:
            names = [m.name.removeprefix("models/") for m in self.client.models.list()
                     if "generateContent" in (getattr(m, "supported_actions", None) or ["generateContent"])]
        except Exception:
            self.fallbacks = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
            return wanted if wanted != "auto" else self.fallbacks.pop(0)
        ranked = rank_flash(names)
        if wanted in names:
            self.fallbacks = [n for n in ranked if n != wanted]
            return wanted
        if not ranked:
            raise RuntimeError(f"No Gemini Flash model is available to this key. Available: {', '.join(names[:20])}")
        if wanted != "auto":
            log.warning("GEMINI_MODEL %r not available to this key; using %r", wanted, ranked[0])
        self.fallbacks = ranked[1:]
        return ranked[0]

    def _config(self, system: str, json_mode: bool):
        kw = dict(temperature=0, system_instruction=system or None)
        if json_mode:
            kw["response_mime_type"] = "application/json"
        if self._thinking_ok:
            # Low latency matters more than deep reasoning here.
            kw["thinking_config"] = self.types.ThinkingConfig(thinking_budget=0)
        return self.types.GenerateContentConfig(**kw)

    def _call_once(self, fn, model, prompt, system, json_mode):
        try:
            return fn(model=model, contents=prompt, config=self._config(system, json_mode))
        except Exception as e:
            if self._thinking_ok and "thinking" in str(e).lower():
                self._thinking_ok = False  # model does not accept a zero budget
                return fn(model=model, contents=prompt, config=self._config(system, json_mode))
            raise

    def _call(self, fn, prompt, system, json_mode, first_chunk=False):
        """Call the current model. If Google says it is overloaded (503/429/5xx), move on to the
        next Flash model, and keep using whichever one answers."""
        tried, last = [], None
        for model in [self.model] + [m for m in self.fallbacks if m != self.model][:3]:
            tried.append(model)
            try:
                r = self._call_once(fn, model, prompt, system, json_mode)
                if first_chunk:  # for streams, an overload error only appears on the first chunk
                    it = iter(r)
                    r = _prepend(next(it, None), it)
                if model != self.model:
                    log.warning("LLM %s busy; switched to %s", self.model, model)
                    self.model = model
                return r
            except Exception as e:
                if not _is_overload(e):
                    raise
                last = e
                log.warning("LLM %s overloaded: %s", model, str(e)[:160])
                time.sleep(0.4)
        raise LLMUnavailable(tried) from last

    def json(self, prompt: str, system: str = "") -> dict:
        r = self._call(self.client.models.generate_content, prompt, system, True)
        return parse_json(r.text or "{}")

    def stream(self, prompt: str, system: str = "") -> Iterator[str]:
        for chunk in self._call(self.client.models.generate_content_stream, prompt, system, False, first_chunk=True):
            if chunk is not None and chunk.text:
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


def _is_overload(e: Exception) -> bool:
    code = getattr(e, "code", None) or getattr(e, "status_code", None)
    text = str(e).upper()
    return code in (429, 500, 502, 503, 504) or any(k in text for k in ("UNAVAILABLE", "RESOURCE_EXHAUSTED", "OVERLOADED"))


def _prepend(head, it):
    if head is not None:
        yield head
    yield from it


def rank_flash(names: list[str]) -> list[str]:
    """General-purpose Flash models, best first: stable before preview (previews are the ones that
    most often answer 503 "high demand"), full Flash before Lite, newest version first."""
    skip = ("image", "tts", "audio", "live", "embedding", "thinking", "vision", "native", "robotics", "computer")
    scored = []
    for n in names:
        m = re.match(r"^gemini-(\d+(?:\.\d+)?)-flash(-lite)?(.*)$", n)
        if not m or any(k in n for k in skip):
            continue
        version, lite, rest = float(m.group(1)), bool(m.group(2)), m.group(3)
        stable = not any(k in rest for k in ("preview", "exp"))
        dated = bool(re.search(r"\d", rest))  # e.g. -preview-09-2025 or -001
        scored.append(((stable, not lite, version, not dated), n))
    return [n for _, n in sorted(scored, reverse=True)]


def pick_flash(names: list[str]) -> str | None:
    ranked = rank_flash(names)
    return ranked[0] if ranked else None
