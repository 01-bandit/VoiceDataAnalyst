import pandas as pd

from vda.theme import ORANGE, TEAL, build_figure, kpi_cards
from vda.viz import ChartSpec, choose_chart, compact, insights


def test_compact_numbers():
    assert compact(1_234_567) == "1.23M"
    assert compact(42) == "42" and compact(0.5) == "0.50" and compact(25_300) == "25.3K"
    assert compact("SP") == "SP"


def test_bar_highlights_the_top_category_in_orange():
    df = pd.DataFrame({"city": ["a", "b", "c"], "revenue": [10.0, 30.0, 20.0]})
    fig = build_figure(choose_chart(df), df)
    colors = list(fig.data[0].marker.color)
    assert colors == [TEAL, ORANGE, TEAL]
    assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"   # sits on light and dark themes


def test_many_categories_become_a_sorted_horizontal_leaderboard():
    df = pd.DataFrame({"state": list("abcdefghij"), "n": [5, 1, 9, 3, 7, 2, 8, 4, 6, 10]})
    bar = build_figure(choose_chart(df), df).data[0]
    assert bar.orientation == "h" and list(bar.x)[-1] == 10 and bar.marker.color[-1] == ORANGE


def test_line_marks_the_peak_and_pie_shows_total():
    df = pd.DataFrame({"month": ["2018-01", "2018-02", "2018-03"], "revenue": [10.0, 30.0, 20.0]})
    fig = build_figure(choose_chart(df), df)
    assert fig.data[1].text[0] == "Peak 30" and fig.data[0].fill == "tozeroy"
    pie = build_figure(ChartSpec("pie", x="month", y="revenue"), df)
    assert "60" in pie.layout.annotations[0].text


def test_metric_and_none_are_not_charts_and_insights_escape_html():
    assert build_figure(ChartSpec("metric", y="n"), pd.DataFrame({"n": [1]})) is None
    assert build_figure(ChartSpec("none"), pd.DataFrame()) is None
    df = pd.DataFrame({"month": ["2018-01", "2018-03"], "revenue": [10.0, 20.0]})
    cards = insights(df, choose_chart(df))
    assert cards[0][1] == "30" and ("Change", "+100%", "2018-01 → 2018-03") in cards
    assert "&lt;b&gt;" in kpi_cards([("<b>", "1", "x")])
