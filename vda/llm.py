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


CALL_TIMEOUT_S = 15     # one model call
TOTAL_BUDGET_S = 35     # stop trying further models after this long
COOLDOWN_S = 300        # a model that was busy is tried last for the next 5 minutes
GONE_COOLDOWN_S = 3600  # a model that answered "not found / not available" is skipped for an hour
# Used only if the model list cannot be fetched.
OFFLINE_GUESS = ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite")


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
        # No retries inside the SDK and a short per-call timeout: when a model is busy we would
        # rather move to the next model quickly (see _call) than wait 40 s for a 504.
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(
            timeout=CALL_TIMEOUT_S * 1000, retry_options=types.HttpRetryOptions(attempts=1)))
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
            names = list(OFFLINE_GUESS)
        order = fallback_order(names)
        if not order:
            raise RuntimeError(f"No Gemini Flash model is available to this key. Available: {', '.join(names[:20])}")
        if wanted in names:
            chosen = wanted
        else:
            if wanted != "auto":
                log.warning("GEMINI_MODEL %r not available to this key; using %r", wanted, order[0])
            chosen = order[0]
        self.fallbacks = [n for n in order if n != chosen]
        return chosen

    def _config(self, system: str, json_mode: bool, model: str = ""):
        if model.startswith("gemma"):
            # Gemma (last-resort fallback) takes no system prompt, JSON mode or thinking settings;
            # the system text is folded into the prompt in _call_once and parse_json is tolerant.
            return self.types.GenerateContentConfig(temperature=0)
        kw = dict(temperature=0, system_instruction=system or None)
        if json_mode:
            kw["response_mime_type"] = "application/json"
        if self._thinking_ok:
            # Low latency matters more than deep reasoning here.
            kw["thinking_config"] = self.types.ThinkingConfig(thinking_budget=0)
        return self.types.GenerateContentConfig(**kw)

    def _call_once(self, fn, model, prompt, system, json_mode):
        if model.startswith("gemma") and system:
            prompt = f"{system}\n\n{prompt}" + ("\n\nReply with one JSON object only." if json_mode else "")
        try:
            return fn(model=model, contents=prompt, config=self._config(system, json_mode, model))
        except Exception as e:
            if self._thinking_ok and "thinking" in str(e).lower():
                self._thinking_ok = False  # model does not accept a zero budget
                return fn(model=model, contents=prompt, config=self._config(system, json_mode, model))
            raise

    def _call(self, fn, prompt, system, json_mode, first_chunk=False):
        """Call the current model. If Google says it is overloaded (503/429/5xx), move on to the
        next Flash model, and keep using whichever one answers."""
        tried, last, deadline = [], None, time.monotonic() + TOTAL_BUDGET_S
        chain = [self.model] + [m for m in self.fallbacks if m != self.model]
        cooling = getattr(self, "_cooldown", {})
        # Models that were busy in the last few minutes go to the back of the queue.
        chain = ([m for m in chain if cooling.get(m, 0) < time.monotonic()]
                 + [m for m in chain if cooling.get(m, 0) >= time.monotonic()])[:5]
        for model in chain:
            if tried and time.monotonic() > deadline:
                break
            tried.append(model)
            t0 = time.monotonic()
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
                gone = _is_gone(e)
                if not (gone or _is_overload(e)):
                    raise
                last = e
                log.warning("LLM %s %s after %.1fs: %s", model, "not usable" if gone else "busy",
                            time.monotonic() - t0, str(e)[:160])
                cooling = {**cooling, model: time.monotonic() + (GONE_COOLDOWN_S if gone else COOLDOWN_S)}
                self._cooldown = cooling
                time.sleep(0.3)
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


def _is_gone(e: Exception) -> bool:
    """Listed but not usable by this key (retired, not offered to new users, no permission)."""
    code = getattr(e, "code", None) or getattr(e, "status_code", None)
    text = str(e).upper()
    return code in (403, 404) or any(k in text for k in ("NOT_FOUND", "NO LONGER AVAILABLE", "PERMISSION_DENIED"))


def _is_overload(e: Exception) -> bool:
    code = getattr(e, "code", None) or getattr(e, "status_code", None)
    text = str(e).upper()
    return code in (408, 429, 500, 502, 503, 504) or any(
        k in text for k in ("UNAVAILABLE", "RESOURCE_EXHAUSTED", "OVERLOADED", "DEADLINE", "TIMEOUT", "TIMED OUT"))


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


def fallback_order(names: list[str]) -> list[str]:
    """Order to try models in: Flash and Flash-Lite interleaved (they have separate capacity, so
    when the big models are all overloaded a Lite one usually still answers), newest first,
    then Gemma models, largest first, as a last resort."""
    ranked = rank_flash(names)
    full = [n for n in ranked if "-lite" not in n]
    lite = [n for n in ranked if "-lite" in n]
    order = []
    for i in range(max(len(full), len(lite))):
        order += full[i:i + 1] + lite[i:i + 1]
    gemma = [n for n in names if re.match(r"^gemma-\d", n) and "-it" in n and "embed" not in n]
    gemma.sort(key=lambda n: (float(re.match(r"^gemma-(\d+(?:\.\d+)?)", n).group(1)),
                              int((re.search(r"(\d+)b", n) or re.search(r"(\d+)", "0")).group(1))), reverse=True)
    return order + gemma


def pick_flash(names: list[str]) -> str | None:
    ranked = rank_flash(names)
    return ranked[0] if ranked else None
