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
    llm._config = lambda system, json_mode: None
    assert llm._call(fake, "p", "", True) == "ok" and llm.model == "b" and calls == ["a", "b"]
    llm.model, llm.fallbacks = "a", ["c"]
    try:
        llm._call(fake, "p", "", True)
        raise AssertionError("should raise")
    except L.LLMUnavailable as e:
        assert e.tried == ["a", "c"]


def test_non_overload_errors_are_not_retried():
    import vda.llm as L

    llm = L.GeminiLLM.__new__(L.GeminiLLM)
    llm.model, llm.fallbacks, llm._thinking_ok = "a", ["b"], False
    llm._config = lambda system, json_mode: None

    def bad(model, contents, config):
        raise ValueError("400 INVALID_ARGUMENT")

    try:
        llm._call(bad, "p", "", True)
        raise AssertionError("should raise")
    except ValueError:
        pass
