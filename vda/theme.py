"""Look and feel: the storefront palette, page CSS and the Plotly charts.

Teal is the brand colour (calm, reads as "money in"), orange is its complement and marks the
one thing to look at first (the top bar, the peak month). Red stays reserved for recording and
errors. Every colour here was picked to work on both the light and the dark background, and
chart backgrounds are transparent so they sit on whichever theme is active.
"""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go

from vda.viz import ChartSpec, compact

TEAL = "#0D9488"
TEAL_SOFT = "rgba(13, 148, 136, 0.16)"
ORANGE = "#F97316"
INK = "#7A8194"          # axis text: >= 4:1 on white and on the dark background
GRID = "rgba(128, 135, 150, 0.16)"
# Categorical order: brand, complement, then hues that keep their distance from both.
PALETTE = [TEAL, ORANGE, "#6366F1", "#EAB308", "#EC4899", "#0EA5E9", "#84CC16", "#A855F7",
           "#14B8A6", "#FB923C", "#818CF8", "#F472B6"]
FONT = "Inter, 'Source Sans Pro', system-ui, sans-serif"


# ---------------------------------------------------------------- charts
def _base(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=16, t=16, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=13, color=INK), colorway=PALETTE,
        hoverlabel=dict(bgcolor="#111827", bordercolor="#111827", font=dict(family=FONT, color="#F9FAFB", size=13)),
        legend=dict(title_text="", orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        bargap=0.28, hovermode="closest",
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, ticks="", title_font=dict(size=12), automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, ticks="", title_font=dict(size=12),
                     automargin=True)
    return fig


def _label(s) -> str:
    return str(s).replace("_", " ")


def _tickformat(y: pd.Series) -> str:
    return ",~s" if y.abs().max() >= 10_000 else ",~r"


def _bar(df: pd.DataFrame, spec: ChartSpec) -> go.Figure:
    d = df[[spec.x, spec.y]].copy()
    d[spec.y] = pd.to_numeric(d[spec.y], errors="coerce")
    labels = d[spec.x].astype(str)
    horizontal = len(d) > 8 or labels.str.len().mean() > 10
    top = d[spec.y].idxmax()
    colors = [ORANGE if i == top else TEAL for i in d.index]
    text = [compact(v) for v in d[spec.y]]
    hover = f"<b>%{{{'y' if horizontal else 'x'}}}</b><br>{_label(spec.y)}: %{{customdata}}<extra></extra>"
    if horizontal:
        # Largest on top reads like a leaderboard.
        order = d[spec.y].sort_values().index
        d, colors = d.loc[order], [colors[list(df.index).index(i)] for i in order]
        text = [compact(v) for v in d[spec.y]]
        bar = go.Bar(y=d[spec.x].astype(str), x=d[spec.y], orientation="h", marker_color=colors, text=text,
                     textposition="outside", customdata=text, hovertemplate=hover, cliponaxis=False)
    else:
        bar = go.Bar(x=d[spec.x].astype(str), y=d[spec.y], marker_color=colors, text=text,
                     textposition="outside", customdata=text, hovertemplate=hover, cliponaxis=False)
    fig = _base(go.Figure(bar), height=max(320, min(620, 34 * len(d) + 80)) if horizontal else 380)
    fig.update_traces(marker_line_width=0, textfont=dict(size=12))
    fig.update_layout(barcornerradius=8, showlegend=False)
    value_axis = fig.update_xaxes if horizontal else fig.update_yaxes
    value_axis(tickformat=_tickformat(d[spec.y]), title_text=_label(spec.y), showgrid=True, gridcolor=GRID)
    (fig.update_yaxes if horizontal else fig.update_xaxes)(title_text="", type="category")
    return fig


def _line(df: pd.DataFrame, spec: ChartSpec) -> go.Figure:
    fig = go.Figure()
    d = df.copy()
    d[spec.y] = pd.to_numeric(d[spec.y], errors="coerce")
    if spec.color:
        for i, (key, g) in enumerate(d.groupby(spec.color, sort=False)):
            c = PALETTE[i % len(PALETTE)]
            fig.add_scatter(x=g[spec.x].astype(str), y=g[spec.y], name=str(key), mode="lines+markers",
                            line=dict(color=c, width=2.5, shape="spline", smoothing=0.6),
                            marker=dict(size=6, color=c),
                            hovertemplate=f"<b>{html.escape(str(key))}</b> · %{{x}}<br>%{{y:,.2f}}<extra></extra>")
    else:
        x = d[spec.x].astype(str)
        fig.add_scatter(x=x, y=d[spec.y], mode="lines+markers", fill="tozeroy", fillcolor=TEAL_SOFT,
                        line=dict(color=TEAL, width=3, shape="spline", smoothing=0.6),
                        marker=dict(size=7, color=TEAL, line=dict(width=2, color="rgba(255,255,255,0.9)")),
                        hovertemplate=f"<b>%{{x}}</b><br>{_label(spec.y)}: %{{y:,.2f}}<extra></extra>",
                        showlegend=False)
        if len(d) > 1 and d[spec.y].notna().any():
            i = d[spec.y].idxmax()
            fig.add_scatter(x=[x[i]], y=[d[spec.y][i]], mode="markers+text", text=[f"Peak {compact(d[spec.y][i])}"],
                            textposition="top center", textfont=dict(color=ORANGE, size=12),
                            marker=dict(size=13, color=ORANGE, line=dict(width=3, color="rgba(255,255,255,0.95)")),
                            hoverinfo="skip", showlegend=False, cliponaxis=False)
    fig = _base(fig)
    fig.update_yaxes(tickformat=_tickformat(d[spec.y]), title_text=_label(spec.y), rangemode="tozero")
    fig.update_xaxes(title_text="")
    fig.update_layout(hovermode="x unified" if spec.color else "closest")
    return fig


def _pie(df: pd.DataFrame, spec: ChartSpec) -> go.Figure:
    vals = pd.to_numeric(df[spec.y], errors="coerce")
    top = int(vals.values.argmax())
    fig = go.Figure(go.Pie(
        labels=df[spec.x].astype(str), values=vals, hole=0.62, sort=False, direction="clockwise",
        marker=dict(colors=PALETTE, line=dict(color="rgba(0,0,0,0)", width=0)),
        pull=[0.06 if i == top else 0 for i in range(len(df))],
        textinfo="percent", textfont=dict(size=12, color="#FFFFFF"),
        hovertemplate="<b>%{label}</b><br>%{value:,.2f} · %{percent}<extra></extra>"))
    fig = _base(fig)
    fig.update_layout(legend=dict(orientation="v", y=0.5, yanchor="middle", x=1.02),
                      annotations=[dict(text=f"<b>{compact(vals.sum())}</b><br><span style='font-size:12px'>"
                                         f"total {html.escape(_label(spec.y))}</span>",
                                    showarrow=False, font=dict(size=22, color=INK, family=FONT))])
    return fig


def _scatter(df: pd.DataFrame, spec: ChartSpec) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=df[spec.x], y=df[spec.y], mode="markers",
        marker=dict(size=11, color=TEAL, opacity=0.75, line=dict(width=1.5, color="rgba(255,255,255,0.85)")),
        hovertemplate=f"{_label(spec.x)}: %{{x:,.2f}}<br>{_label(spec.y)}: %{{y:,.2f}}<extra></extra>"))
    fig = _base(fig)
    fig.update_xaxes(title_text=_label(spec.x), showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title_text=_label(spec.y))
    return fig


def build_figure(spec: ChartSpec, df: pd.DataFrame) -> go.Figure | None:
    """The Plotly figure for a chart spec, or None for metric/none (those are not charts)."""
    if df is None or df.empty or spec.kind not in ("bar", "line", "pie", "scatter"):
        return None
    return {"bar": _bar, "line": _line, "pie": _pie, "scatter": _scatter}[spec.kind](df, spec)


# ---------------------------------------------------------------- page
def kpi_cards(items: list[tuple[str, str, str]]) -> str:
    """HTML for a row of KPI cards: (label, value, footnote)."""
    cards = "".join(
        f'<div class="vda-kpi"><div class="vda-kpi-label">{html.escape(lbl)}</div>'
        f'<div class="vda-kpi-value">{html.escape(val)}</div>'
        f'<div class="vda-kpi-sub">{html.escape(sub)}</div></div>'
        for lbl, val, sub in items)
    return f'<div class="vda-kpis">{cards}</div>'


def hero(badges: list[tuple[str, str]]) -> str:
    """The header banner. badges: (text, tone) with tone in ok | warn | bad | plain."""
    pills = "".join(f'<span class="vda-pill vda-{tone}">{html.escape(t)}</span>' for t, tone in badges)
    return f"""
<div class="vda-hero">
  <div class="vda-hero-icon" aria-hidden="true">🛍️</div>
  <div>
    <div class="vda-eyebrow">Store insights · voice first</div>
    <h1>Voice Data Analyst</h1>
    <p>Ask your store data a question out loud: sales, products, customers, deliveries.
       Speech recognition and the voice run locally on this laptop.</p>
    <div class="vda-pills">{pills}</div>
  </div>
</div>"""


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
/* Inter for text; spans are left alone so Streamlit's Material icon font keeps working. */
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp input, .stApp textarea,
.stApp [class*="vda-"] {{ font-family: {FONT} !important; }}
.block-container {{ padding-top: 1.6rem; max-width: 1200px; }}
h1, h2, h3 {{ letter-spacing: -0.02em; }}

/* Header banner */
.vda-hero {{ display: flex; gap: 1.1rem; align-items: flex-start; padding: 1.4rem 1.6rem; margin-bottom: 1rem;
  border-radius: 20px; color: #fff;
  background: radial-gradient(120% 140% at 100% 0%, rgba(249,115,22,.55) 0%, rgba(249,115,22,0) 55%),
              linear-gradient(135deg, #0F766E 0%, #0D9488 55%, #14B8A6 100%);
  box-shadow: 0 10px 30px -12px rgba(13,148,136,.55); }}
.vda-hero h1 {{ color: #fff; font-size: 2.1rem; font-weight: 800; margin: .1rem 0 .3rem; padding: 0; }}
.vda-hero p {{ margin: 0 0 .8rem; opacity: .92; font-size: 1.02rem; max-width: 46rem; }}
.vda-hero-icon {{ font-size: 2.2rem; line-height: 1; background: rgba(255,255,255,.18); border-radius: 16px;
  padding: .7rem; backdrop-filter: blur(4px); }}
.vda-eyebrow {{ text-transform: uppercase; letter-spacing: .12em; font-size: .72rem; font-weight: 700; opacity: .85; }}
.vda-pills {{ display: flex; flex-wrap: wrap; gap: .45rem; }}
.vda-pill {{ font-size: .8rem; font-weight: 600; padding: .28rem .7rem; border-radius: 999px;
  background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.28); }}
.vda-pill.vda-ok::before {{ content: "●"; color: #86EFAC; margin-right: .35rem; }}
.vda-pill.vda-warn::before {{ content: "●"; color: #FDBA74; margin-right: .35rem; }}
.vda-pill.vda-bad::before {{ content: "●"; color: #FCA5A5; margin-right: .35rem; }}

/* KPI cards: translucent so they suit both themes */
.vda-kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .75rem; margin: .4rem 0 1rem; }}
.vda-kpi {{ padding: .85rem 1rem; border-radius: 16px; background: rgba(13,148,136,.07);
  border: 1px solid rgba(13,148,136,.18); position: relative; overflow: hidden; }}
.vda-kpi::after {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: {TEAL}; }}
.vda-kpi:nth-child(2)::after {{ background: {ORANGE}; }}
.vda-kpi:nth-child(3)::after {{ background: #6366F1; }}
.vda-kpi:nth-child(4)::after {{ background: #EAB308; }}
.vda-kpi-label {{ font-size: .74rem; text-transform: uppercase; letter-spacing: .08em; font-weight: 700; opacity: .65; }}
.vda-kpi-value {{ font-size: 1.55rem; font-weight: 800; letter-spacing: -0.02em; margin-top: .15rem;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.vda-kpi-sub {{ font-size: .8rem; opacity: .65; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}

/* Example questions as product-style tiles */
.st-key-examples button {{ min-height: 5.2rem; border-radius: 16px; text-align: left; justify-content: flex-start;
  border: 1px solid rgba(13,148,136,.25); background: rgba(13,148,136,.05); transition: all .15s ease; }}
.st-key-examples button:hover {{ border-color: {TEAL}; background: rgba(13,148,136,.12); transform: translateY(-2px);
  box-shadow: 0 8px 20px -12px rgba(13,148,136,.6); }}
.vda-section {{ font-size: .78rem; text-transform: uppercase; letter-spacing: .1em; font-weight: 700; opacity: .6;
  margin: .6rem 0 .4rem; }}

/* Conversation */
[data-testid="stChatMessage"] {{ border-radius: 18px; padding: .9rem 1.1rem; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]),
[data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) {{
  border: 1px solid rgba(13,148,136,.2); background: rgba(13,148,136,.04); }}
[data-testid="stPlotlyChart"] {{ border-radius: 16px; border: 1px solid rgba(128,135,150,.18); padding: .5rem .25rem .25rem; }}
[data-testid="stDataFrame"] {{ border-radius: 12px; overflow: hidden; }}
[data-testid="stSidebar"] h3 {{ font-size: .8rem; text-transform: uppercase; letter-spacing: .1em; opacity: .7; }}
[data-testid="stExpander"] details {{ border-radius: 14px; }}
.stButton button[kind="primary"], .stFormSubmitButton button {{ border-radius: 999px; font-weight: 600; }}
</style>
"""
