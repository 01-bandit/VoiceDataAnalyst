"""GroqLLM with a fake client: request shape, JSON mode, rate-limit fallback, streaming."""
from types import SimpleNamespace as NS

import vda.llm as L


class RateLimited(Exception):
    status_code = 429

    def __init__(self, msg, retry_after="7"):
        super().__init__(msg)
        self.response = NS(headers={"retry-after": retry_after})


class BadRequest(Exception):
    status_code = 400


def reply(text):
    return NS(choices=[NS(message=NS(content=text))])


def chunks(*parts):
    return iter([NS(choices=[])] + [NS(choices=[NS(delta=NS(content=p))]) for p in parts])


def make(model="openai/gpt-oss-120b", busy=(), create=None):
    llm = L.GroqLLM.__new__(L.GroqLLM)
    calls = []

    def default(**kw):
        calls.append(kw)
        if kw["model"] in busy:
            raise RateLimited("429 rate_limit_exceeded: tokens per minute")
        if kw["stream"]:
            return chunks("<think>hmm</think>Revenue ", "rose.")
        return reply('{"action": "sql", "sql": "SELECT 1"}')

    llm.client = NS(chat=NS(completions=NS(create=create or default)))
    llm.model = model
    llm.fallbacks = [m for m in L.groq_order(list(L.GROQ_PREFERRED)) if m != model]
    llm._cooldown = {}
    return llm, calls


def test_order_prefers_strong_models_and_skips_audio():
    names = ["whisper-large-v3", "llama-3.1-8b-instant", "llama-3.3-70b-versatile", "some/new-model",
             "openai/gpt-oss-120b", "meta-llama/llama-prompt-guard-2-86m"]
    assert L.groq_order(names) == ["openai/gpt-oss-120b", "llama-3.3-70b-versatile",
                                   "llama-3.1-8b-instant", "some/new-model"]


def test_json_request_shape():
    llm, calls = make()
    assert llm.json("q", "sys") == {"action": "sql", "sql": "SELECT 1"}
    kw = calls[0]
    assert kw["response_format"] == {"type": "json_object"} and kw["reasoning_effort"] == "low"
    assert kw["messages"][0]["role"] == "system" and "JSON" in kw["messages"][0]["content"]
    assert kw["temperature"] == 0 and kw["stream"] is False


def test_rate_limit_moves_on_and_uses_retry_after(monkeypatch):
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    llm, calls = make(busy={"openai/gpt-oss-120b"})
    assert "".join(llm.stream("explain")) == "Revenue rose."
    assert [c["model"] for c in calls] == ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]
    assert llm.model == "llama-3.3-70b-versatile"
    wait = llm._cooldown["openai/gpt-oss-120b"] - L.time.monotonic()
    assert 5 < wait <= 7 and llm.embed(["x"]) is None


def test_model_without_json_mode_is_retried_plainly():
    seen = []

    def create(**kw):
        seen.append(dict(kw))
        if "response_format" in kw:
            raise BadRequest("400 response_format json_object is not supported by this model")
        return reply('<think>x</think>{"action": "clarify", "question": "Which year?"}')

    llm, _ = make("llama-3.1-8b-instant", create=create)
    assert llm.json("q")["action"] == "clarify"
    assert "response_format" in seen[0] and "response_format" not in seen[1]
    llm.json("q")
    assert "response_format" not in seen[2]   # remembered for that model


def test_all_rate_limited_raises_unavailable(monkeypatch):
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    llm, _ = make(busy=set(L.GROQ_PREFERRED))
    try:
        llm.json("q")
        raise AssertionError("should raise")
    except L.LLMUnavailable as e:
        assert len(e.tried) == 5


def test_make_llm_auto(monkeypatch):
    monkeypatch.setattr(L, "settings", NS(llm_provider="auto", groq_api_key="k"))
    monkeypatch.setattr(L, "GroqLLM", lambda: "groq")
    monkeypatch.setattr(L, "GeminiLLM", lambda: "gemini")
    assert L.make_llm() == "groq"
    monkeypatch.setattr(L, "settings", NS(llm_provider="auto", groq_api_key=""))
    assert L.make_llm() == "gemini"
    assert L.make_llm("groq") == "groq"
