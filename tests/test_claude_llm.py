"""ClaudeLLM with a fake Anthropic client: request shape, JSON parsing, refusals, streaming, fallback."""
from types import SimpleNamespace as NS

import vda.llm as L


class Overloaded(Exception):
    status_code = 529


class FakeStream:
    def __init__(self, parts):
        self.text_stream = iter(parts)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeMessages:
    def __init__(self, log, busy=()):
        self.log, self.busy = log, set(busy)

    def create(self, **kw):
        self.log.append(kw)
        if kw["model"] in self.busy:
            raise Overloaded("529 overloaded_error")
        text = NS(type="text", text='Sure: {"action": "sql", "sql": "SELECT 1"}')
        return NS(stop_reason="end_turn", content=[NS(type="thinking", thinking="..."), text])

    def stream(self, **kw):
        self.log.append(kw)
        if kw["model"] in self.busy:
            raise Overloaded("529 overloaded_error")
        return FakeStream(["Revenue ", "rose."])


def make(model="claude-opus-5-5", busy=()):
    llm = L.ClaudeLLM.__new__(L.ClaudeLLM)
    calls = []
    msgs = FakeMessages(calls, busy)
    llm.client = NS(messages=msgs, beta=NS(messages=msgs))
    llm.model = model
    llm.fallbacks = [m for m in L.CLAUDE_MODELS if m != model]
    llm._cooldown = {}
    return llm, calls


def test_json_request_shape_and_text_only_parsing():
    llm, calls = make()
    assert llm.json("q", "sys") == {"action": "sql", "sql": "SELECT 1"}
    kw = calls[0]
    assert kw["model"] == "claude-opus-5-5" and kw["output_config"] == {"effort": "low"}
    assert "temperature" not in kw and "thinking" not in kw
    assert kw["system"].startswith("sys") and "JSON" in kw["system"]
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]


def test_haiku_gets_no_server_side_fallback():
    llm, calls = make("claude-haiku-5-5")
    llm.json("q")
    assert "fallbacks" not in calls[0] and "betas" not in calls[0]


def test_refusal_becomes_refuse_action():
    llm, _ = make()
    llm.client.beta.messages.create = lambda **kw: NS(stop_reason="refusal", content=[])
    assert llm.json("q")["action"] == "refuse"


def test_stream_and_overload_fallback():
    llm, calls = make(busy={"claude-opus-5-5"})
    assert "".join(llm.stream("explain")) == "Revenue rose."
    assert [c["model"] for c in calls] == ["claude-opus-5-5", "claude-sonnet-5-5"]
    assert llm.model == "claude-sonnet-5-5" and llm.embed(["x"]) is None


def test_all_busy_raises_unavailable():
    llm, _ = make(busy=set(L.CLAUDE_MODELS))
    L.time.sleep, orig = (lambda s: None), L.time.sleep
    try:
        llm.json("q")
        raise AssertionError("should raise")
    except L.LLMUnavailable as e:
        assert e.tried == list(L.CLAUDE_MODELS)
    finally:
        L.time.sleep = orig


def test_make_llm_auto(monkeypatch):
    monkeypatch.setattr(L, "settings", NS(llm_provider="auto", anthropic_api_key="k"))
    monkeypatch.setattr(L, "ClaudeLLM", lambda: "claude")
    monkeypatch.setattr(L, "GeminiLLM", lambda: "gemini")
    assert L.make_llm() == "claude"
    monkeypatch.setattr(L, "settings", NS(llm_provider="auto", anthropic_api_key=""))
    assert L.make_llm() == "gemini"
    assert L.make_llm("anthropic") == "claude"
