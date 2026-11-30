"""Pick a chart that suits the result, and compute the facts the spoken summary is allowed to use."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class ChartSpec:
    kind: str            # bar | line | pie | scatter | metric | none
    x: str | None = None
    y: str | None = None
    color: str | None = None


def _is_time(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        sample = s.dropna().astype(str).head(20)
        if len(sample) and sample.str.match(r"^\d{4}(-\d{2})?(-\d{2})?").all():
            return True
    name = (s.name or "").lower()
    return any(k in name for k in ("month", "year", "date", "week", "day", "quarter", "period")) and s.nunique() > 1


def choose_chart(df: pd.DataFrame, hint: dict | None = None) -> ChartSpec:
    if df is None or df.empty:
        return ChartSpec("none")
    hint = hint or {}
    nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not _is_time(df[c])]
    others = [c for c in df.columns if c not in nums]
    if len(df) == 1 and len(nums) >= 1 and len(df.columns) <= 2:
        return ChartSpec("metric", y=nums[0])
    if not nums:
        return ChartSpec("none")
    y = hint.get("y") if hint.get("y") in nums else nums[0]
    times = [c for c in others if _is_time(df[c])]
    if times:
        color = next((c for c in others if c != times[0] and df[c].nunique() <= 12), None)
        return ChartSpec("line", x=times[0], y=y, color=color)
    if others and len(df) <= 40:
        x = hint.get("x") if hint.get("x") in others else others[0]
        kind = "pie" if hint.get("type") == "pie" and len(df) <= 8 else "bar"
        return ChartSpec(kind, x=x, y=y)
    if len(nums) >= 2:
        return ChartSpec("scatter", x=nums[0], y=nums[1])
    return ChartSpec("none")


def facts(df: pd.DataFrame, spec: ChartSpec, max_rows: int = 12) -> str:
    """Numbers computed in pandas, so the spoken summary never has to do arithmetic."""
    if df is None or df.empty:
        return "The query returned no rows."
    lines = [f"rows returned: {len(df)}", f"columns: {', '.join(map(str, df.columns))}"]
    if spec.y and spec.y in df:
        y = pd.to_numeric(df[spec.y], errors="coerce")
        label_col = spec.x if spec.x in df else None
        total, mean = y.sum(), y.mean()
        lines.append(f"{spec.y}: total {total:,.2f}, average {mean:,.2f}, min {y.min():,.2f}, max {y.max():,.2f}")
        if label_col and len(df) > 1:
            imax, imin = y.idxmax(), y.idxmin()
            lines.append(f"highest: {df.loc[imax, label_col]} = {y[imax]:,.2f}"
                         f" ({(y[imax] / mean - 1) * 100:+.0f}% vs average"
                         f"{f', {y[imax] / total * 100:.0f}% of total' if total else ''})")
            lines.append(f"lowest: {df.loc[imin, label_col]} = {y[imin]:,.2f}")
            if spec.kind == "line" and len(y) >= 2 and y.iloc[0]:
                lines.append(f"first {df[label_col].iloc[0]} = {y.iloc[0]:,.2f}, last {df[label_col].iloc[-1]} = "
                             f"{y.iloc[-1]:,.2f} ({(y.iloc[-1] / y.iloc[0] - 1) * 100:+.0f}% change)")
    lines.append("first rows:\n" + df.head(max_rows).to_string(index=False, max_colwidth=40))
    return "\n".join(lines)


def compact(v) -> str:
    """Short, readable number: 1234567 -> 1.23M, 0.5 -> 0.5, 42 -> 42."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if pd.isna(v):
        return "–"
    a = abs(v)
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= size:
            return f"{v / size:,.{2 if a < size * 10 else 1}f}".rstrip("0").rstrip(".") + suffix
    return f"{v:,.0f}" if v == int(v) else f"{v:,.2f}"


def insights(df: pd.DataFrame, spec: ChartSpec) -> list[tuple[str, str, str]]:
    """Headline cards for an answer: (label, value, footnote). Empty when there is nothing to headline."""
    if df is None or df.empty or not spec.y or spec.y not in df or spec.kind in ("metric", "none", "scatter"):
        return []
    y = pd.to_numeric(df[spec.y], errors="coerce")
    name = str(spec.y).replace("_", " ")
    out = [(f"Total {name}", compact(y.sum()), f"across {len(df):,} rows")]
    if spec.x in df and len(df) > 1:
        imax, imin = y.idxmax(), y.idxmin()
        share = f"{y[imax] / y.sum() * 100:.0f}% of total" if y.sum() else ""
        out.append(("Top", str(df.loc[imax, spec.x]), f"{compact(y[imax])} · {share}".strip(" ·")))
        if spec.kind == "line" and not spec.color and y.iloc[0]:
            change = (y.iloc[-1] / y.iloc[0] - 1) * 100
            out.append(("Change", f"{change:+.0f}%", f"{df[spec.x].iloc[0]} → {df[spec.x].iloc[-1]}"))
        else:
            out.append(("Lowest", str(df.loc[imin, spec.x]), compact(y[imin])))
    out.append((f"Average {name}", compact(y.mean()), f"median {compact(y.median())}"))
    return out
