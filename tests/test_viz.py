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
