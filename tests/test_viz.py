import pandas as pd

from vda.viz import choose_chart, facts


def test_time_series_is_line():
    df = pd.DataFrame({"month": ["2018-01", "2018-02", "2018-03"], "revenue": [10.0, 30.0, 20.0]})
    spec = choose_chart(df)
    assert spec.kind == "line" and spec.x == "month"
    assert "highest: 2018-02" in facts(df, spec)


def test_categories_are_bar_and_single_value_is_metric():
    assert choose_chart(pd.DataFrame({"city": ["a", "b"], "n": [1, 2]})).kind == "bar"
    assert choose_chart(pd.DataFrame({"n": [5]})).kind == "metric"
    assert choose_chart(pd.DataFrame({"name": ["x"], "city": ["y"]})).kind == "none"


def test_pick_flash_prefers_newest_stable_full_flash():
    from vda.llm import pick_flash

    names = ["gemini-2.0-flash", "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-flash-image",
             "gemini-3-flash-preview", "gemini-2.5-pro", "gemini-embedding-001", "gemini-2.5-flash-preview-tts"]
    assert pick_flash(names) == "gemini-2.5-flash"          # stable beats a newer preview
    assert pick_flash(["gemini-3-flash-preview"]) == "gemini-3-flash-preview"
    from vda.llm import rank_flash
    assert rank_flash(names)[:3] == ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.5-flash-lite"]
    assert pick_flash(["gemini-2.5-pro"]) is None



def test_falls_back_to_next_model_when_overloaded(monkeypatch):
    import vda.llm as L

    monkeypatch.setattr(L.time, "sleep", lambda s: None)

    class Overloaded(Exception):
        code = 503

    calls = []

    def fake(model, contents, config):
        calls.append(model)
        if model != "b":
            raise Overloaded("503 UNAVAILABLE high demand")
        return "ok"

    llm = L.GeminiLLM.__new__(L.GeminiLLM)
    llm.model, llm.fallbacks, llm._thinking_ok = "a", ["b", "c"], False
    llm._config = lambda system, json_mode, model="": None
    assert llm._call(fake, "p", "", True) == "ok" and llm.model == "b" and calls == ["a", "b"]
    llm.model, llm.fallbacks, llm._cooldown = "a", ["c"], {}
    try:
        llm._call(fake, "p", "", True)
        raise AssertionError("should raise")
    except L.LLMUnavailable as e:
        assert e.tried == ["a", "c"]


def test_non_overload_errors_are_not_retried():
    import vda.llm as L

    llm = L.GeminiLLM.__new__(L.GeminiLLM)
    llm.model, llm.fallbacks, llm._thinking_ok = "a", ["b"], False
    llm._config = lambda system, json_mode, model="": None

    def bad(model, contents, config):
        raise ValueError("400 INVALID_ARGUMENT")

    try:
        llm._call(bad, "p", "", True)
        raise AssertionError("should raise")
    except ValueError:
        pass



def test_fallback_interleaves_lite_models_and_ends_with_gemma():
    from vda.llm import fallback_order

    names = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite",
             "gemini-3.1-flash-lite", "gemma-4-27b-it", "gemma-4-4b-it", "gemini-embedding-001"]
    assert fallback_order(names) == ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.7-flash",
                                     "gemini-3.1-flash-lite", "gemini-3.5-flash", "gemma-4-27b-it", "gemma-4-4b-it"]


def test_listed_but_retired_model_is_skipped(monkeypatch):
    import vda.llm as L

    monkeypatch.setattr(L.time, "sleep", lambda s: None)

    class Gone(Exception):
        code = 404

    def fake(model, contents, config):
        if model == "gemini-2.5-flash":
            raise Gone("404 NOT_FOUND: no longer available")
        return "ok"

    llm = L.GeminiLLM.__new__(L.GeminiLLM)
    llm.model, llm.fallbacks, llm._thinking_ok = "gemini-2.5-flash", ["gemini-3.5-flash-lite"], False
    llm._config = lambda system, json_mode, model="": None
    assert llm._call(fake, "p", "", True) == "ok" and llm.model == "gemini-3.5-flash-lite"


def test_timeouts_count_as_unavailable():
    from vda.llm import _is_overload

    class E(Exception):
        code = 504

    assert _is_overload(E("504 DEADLINE_EXCEEDED"))
    assert _is_overload(Exception("Read timed out"))



def test_busy_model_is_tried_last_next_time(monkeypatch):
    import vda.llm as L

    monkeypatch.setattr(L.time, "sleep", lambda s: None)

    class Busy(Exception):
        code = 503

    calls = []

    def fake(model, contents, config):
        calls.append(model)
        if model == "new":
            raise Busy("503")
        return "ok"

    llm = L.GeminiLLM.__new__(L.GeminiLLM)
    llm.model, llm.fallbacks, llm._thinking_ok = "new", ["gemini-2.5-flash"], False
    llm._config = lambda system, json_mode, model="": None
    llm.model = "new"
    llm._call(fake, "p", "", True)
    llm.model = "new"   # even if it is still the configured model...
    calls.clear()
    llm._call(fake, "p", "", True)
    assert calls == ["gemini-2.5-flash"]   # ...the busy one is skipped while it cools down
