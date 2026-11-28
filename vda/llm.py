"""Thin wrappers around the Groq and Gemini APIs so the rest of the code can be tested with a fake."""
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
    """Every model we tried was overloaded or rate limited (503, 429, ...)."""

    def __init__(self, tried: list[str]):
        self.tried = tried
        super().__init__("The LLM is overloaded right now (tried " + ", ".join(tried) + "). "
                         "Please ask again in a few seconds.")


class _ModelChain:
    """Shared fallback logic: try the current model, and if the provider says it is busy, move on to
    the next one, keeping whichever answers. Subclasses set self.model / self.fallbacks and
    implement _call_once(fn, model, prompt, system, json_mode)."""

    total_budget_s = TOTAL_BUDGET_S
    model: str
    fallbacks: list[str]

    def _call(self, fn, prompt, system, json_mode, first_chunk=False):
        """Call the current model. If the provider says it is overloaded (503/529/429/5xx), move on
        to the next model, and keep using whichever one answers."""
        tried, last, deadline = [], None, time.monotonic() + self.total_budget_s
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
                cooling = {**cooling, model: time.monotonic() + self._cooldown_s(e, gone)}
                self._cooldown = cooling
                time.sleep(0.3)
        raise LLMUnavailable(tried) from last

    def _cooldown_s(self, e, gone) -> float:
        return GONE_COOLDOWN_S if gone else COOLDOWN_S


class GeminiLLM(_ModelChain):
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


# Groq models, best for SQL first. Each model has its own free-tier rate limit, so when one answers
# 429 the next one usually still has room. Names Groq does not list for this key are skipped.
GROQ_PREFERRED = (
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "moonshotai/kimi-k2-instruct-0905",
    "moonshotai/kimi-k2-instruct",
    "qwen/qwen3-32b",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "openai/gpt-oss-20b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "llama-3.1-8b-instant",
)
GROQ_SKIP = ("whisper", "tts", "guard", "playai", "orpheus", "distil", "compound", "allam", "prompt-guard")
GROQ_CALL_TIMEOUT_S = 20
JSON_ONLY = "\n\nReply with one JSON object only, no other text."


def groq_order(available: list[str]) -> list[str]:
    """Preferred models that this key can use, then any other chat models Groq lists."""
    avail = [n for n in available if not any(k in n.lower() for k in GROQ_SKIP)]
    return [m for m in GROQ_PREFERRED if m in avail] + sorted(m for m in avail if m not in GROQ_PREFERRED)


class GroqLLM(_ModelChain):
    """Open models on Groq (free tier). Same interface and fallback behaviour as GeminiLLM.

    Free-tier limits are per model and per minute, so a 429 (or a 413 "request too large for this
    model's token limit") moves on to the next model, and that model sits out for as long as Groq's
    retry-after header says. Groq has no embeddings endpoint, so embed() returns None and table
    retrieval uses the local word-overlap scoring.
    """

    def __init__(self, api_key: str | None = None, model: str | None = None):
        from groq import Groq

        key = api_key or settings.groq_api_key
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to .env (see .env.example).")
        # One SDK retry for network blips, then our own chain moves to the next model.
        self.client = Groq(api_key=key, timeout=GROQ_CALL_TIMEOUT_S, max_retries=1)
        wanted = (model or settings.groq_model or "auto").strip()
        try:
            names = [m.id for m in self.client.models.list().data if getattr(m, "active", True)]
        except Exception:
            names = list(GROQ_PREFERRED)
        order = groq_order(names) or list(GROQ_PREFERRED)
        if wanted != "auto" and wanted not in names:
            log.warning("GROQ_MODEL %r not available to this key; using %r", wanted, order[0])
        self.model = wanted if wanted in names else order[0]
        self.fallbacks = [m for m in order if m != self.model]
        log.info("LLM model=%s fallbacks=%s", self.model, self.fallbacks[:4])

    def _kwargs(self, model, prompt, system, json_mode, stream):
        msgs = [{"role": "system", "content": (system or "") + (JSON_ONLY if json_mode else "")},
                {"role": "user", "content": prompt}]
        if not msgs[0]["content"].strip():
            msgs.pop(0)
        kw = dict(model=model, messages=msgs, temperature=0, max_tokens=2048, stream=stream)
        if json_mode and model not in getattr(self, "_no_json_mode", set()):
            kw["response_format"] = {"type": "json_object"}
        # Keep reasoning models quick and keep their reasoning out of the answer text.
        if "gpt-oss" in model:
            kw["reasoning_effort"] = "low"
        elif "qwen3" in model:
            kw["reasoning_effort"] = "none"
        return kw

    def _call_once(self, fn, model, prompt, system, json_mode):
        stream = fn == "stream"
        kw = self._kwargs(model, prompt, system, json_mode, stream)
        try:
            r = self.client.chat.completions.create(**kw)
        except Exception as e:
            text = str(e).lower()
            code = getattr(e, "status_code", None)
            if code == 400 and ("response_format" in text or "json" in text or "reasoning" in text):
                # This model does not take JSON mode or the reasoning setting: drop both and retry.
                self._no_json_mode = getattr(self, "_no_json_mode", set()) | {model}
                kw.pop("response_format", None)
                kw.pop("reasoning_effort", None)
                r = self.client.chat.completions.create(**kw)
            else:
                raise
        return _groq_text_stream(r) if stream else r

    def _cooldown_s(self, e, gone):
        retry = _retry_after(e)
        return retry if retry is not None and not gone else super()._cooldown_s(e, gone)

    def json(self, prompt: str, system: str = "") -> dict:
        r = self._call("json", prompt, system, True)
        return parse_json(_strip_think(r.choices[0].message.content or "") or "{}")

    def stream(self, prompt: str, system: str = "") -> Iterator[str]:
        for text in self._call("stream", prompt, system, False, first_chunk=True):
            if text:
                yield text

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        return None  # no embeddings endpoint; retrieval uses lexical scoring


def _groq_text_stream(r):
    """Text deltas from a Groq stream, with any <think>...</think> section left out."""
    thinking = False
    for chunk in r:
        if not chunk.choices:
            continue
        t, out = chunk.choices[0].delta.content or "", ""
        while t:
            if thinking:
                end = t.find("</think>")
                if end < 0:
                    break
                thinking, t = False, t[end + len("</think>"):]
            else:
                start = t.find("<think>")
                if start < 0:
                    out += t
                    break
                out, thinking, t = out + t[:start], True, t[start + len("<think>"):]
        if out:
            yield out


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def _retry_after(e) -> float | None:
    """Seconds from Groq's retry-after header, if the error carries one."""
    try:
        v = e.response.headers.get("retry-after")
        return min(float(v), COOLDOWN_S) if v is not None else None
    except Exception:
        return None


def make_llm(provider: str | None = None) -> LLM:
    """The LLM named by LLM_PROVIDER: groq, gemini, or auto (Groq if GROQ_API_KEY is set)."""
    provider = (provider or settings.llm_provider or "auto").strip().lower()
    if provider == "auto":
        provider = "groq" if settings.groq_api_key else "gemini"
    if provider == "groq":
        return GroqLLM()
    if provider in ("gemini", "google"):
        return GeminiLLM()
    raise RuntimeError(f"LLM_PROVIDER={provider!r} is not supported; use 'groq', 'gemini' or 'auto'.")


def _is_gone(e: Exception) -> bool:
    """Listed but not usable by this key (retired, not offered to new users, no permission)."""
    code = getattr(e, "code", None) or getattr(e, "status_code", None)
    text = str(e).upper()
    return code in (403, 404) or any(k in text for k in ("NOT_FOUND", "NO LONGER AVAILABLE", "PERMISSION_DENIED"))


def _is_overload(e: Exception) -> bool:
    code = getattr(e, "code", None) or getattr(e, "status_code", None)
    text = str(e).upper()
    return code in (408, 413, 429, 500, 502, 503, 504, 529) or any(
        k in text for k in ("UNAVAILABLE", "RESOURCE_EXHAUSTED", "RATE_LIMIT", "OVERLOADED", "DEADLINE", "TIMEOUT", "TIMED OUT"))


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
