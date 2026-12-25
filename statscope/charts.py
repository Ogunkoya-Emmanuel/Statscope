"""Plotly charts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .analysis import nice, summarize_column, time_trend

PRIMARY = "#17936a"
ACCENT = "#e39a0b"
MUTED = "#93a59b"
PALETTE = [PRIMARY, ACCENT, "#7b4a9e", "#3a86c8", "#d0544a", "#6b7f2a", "#c06a9b", "#5d6b76"]
MAX_POINTS = 5000


def _style(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), showlegend=False, title_font_size=15)
    return fig


def histogram(s: pd.Series, name: str, summary: dict | None = None) -> go.Figure:
    x = s.dropna().astype(float)
    fig = px.histogram(
        x=x,
        nbins=min(50, max(10, int(np.sqrt(len(x))))),
        color_discrete_sequence=[PRIMARY],
        labels={"x": name, "count": "Rows"},
        title=f"How {name} is spread out",
    )
    if summary:
        fig.add_vline(
            x=summary["median"],
            line_dash="dash",
            line_color=ACCENT,
            annotation_text="typical (median)",
            annotation_position="top",
        )
    fig.update_yaxes(title="Number of rows")
    fig.update_traces(marker_line_width=0.5, marker_line_color="white")
    return _style(fig)


def box(s: pd.Series, name: str) -> go.Figure:
    fig = px.box(
        x=s.dropna().astype(float),
        points="outliers",
        color_discrete_sequence=[PRIMARY],
        labels={"x": name},
        title="Box plot (dots = possible outliers)",
    )
    return _style(fig, 200)


def category_bars(summary: dict, name: str) -> go.Figure:
    counts = summary["top_counts"].copy()
    if summary["other_count"]:
        counts.loc["Other"] = summary["other_count"]
    fig = px.bar(
        x=counts.values,
        y=counts.index.astype(str),
        orientation="h",
        color_discrete_sequence=[PRIMARY],
        labels={"x": "Rows", "y": name},
        title=f"Most common values in {name}",
        text=counts.values,
    )
    fig.update_yaxes(autorange="reversed", type="category")
    return _style(fig, max(260, 32 * len(counts) + 80))


def boolean_bar(summary: dict, name: str) -> go.Figure:
    fig = px.bar(
        x=["Yes", "No"],
        y=[summary["yes"], summary["no"]],
        color=["Yes", "No"],
        color_discrete_map={"Yes": PRIMARY, "No": MUTED},
        text=[summary["yes"], summary["no"]],
        labels={"x": name, "y": "Rows"},
        title=name,
    )
    return _style(fig, 260)


def timeline(summary: dict, name: str) -> go.Figure:
    per = summary["per_period"]
    labels = {"h": "hour", "D": "day", "M": "month", "Y": "year"}
    fig = px.bar(
        x=per.index.to_timestamp(),
        y=per.values,
        color_discrete_sequence=[PRIMARY],
        labels={"x": name, "y": "Rows"},
        title=f"Number of entries per {labels.get(summary['period'], 'period')}",
    )
    return _style(fig)


def weekday_bars(summary: dict) -> go.Figure:
    w = summary["weekday"]
    fig = px.bar(
        x=[d[:3] for d in w.index],
        y=w.values,
        color_discrete_sequence=[PRIMARY],
        labels={"x": "Day of week", "y": "Rows"},
        title="Entries by day of the week",
    )
    return _style(fig, 260)


def word_bars(summary: dict, name: str) -> go.Figure:
    words = summary["top_words"][:15]
    fig = px.bar(
        x=[c for _, c in words],
        y=[w for w, _ in words],
        orientation="h",
        color_discrete_sequence=[PRIMARY],
        labels={"x": "Times used", "y": "Word"},
        title=f"Most used words in {name}",
    )
    fig.update_yaxes(autorange="reversed")
    return _style(fig, max(260, 26 * len(words) + 80))


def missing_bars(missing: list[dict]) -> go.Figure:
    m = missing[:25]
    fig = px.bar(
        x=[d["pct"] for d in m],
        y=[d["column"] for d in m],
        orientation="h",
        color_discrete_sequence=[ACCENT],
        labels={"x": "% missing", "y": "Column"},
        text=[f"{d['pct']:.0f}%" for d in m],
    )
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(range=[0, 100], ticksuffix="%", title=None)
    fig.update_yaxes(title=None)
    return _style(fig, max(240, 28 * len(m) + 80))


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    # green = rise together, purple = opposite, safe for colour-blind readers
    fig = px.imshow(
        corr.round(2),
        text_auto=True,
        color_continuous_scale="PRGn",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="How the number columns move together",
    )
    size = max(380, 45 * len(corr) + 120)
    fig.update_layout(height=size, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def scatter(df: pd.DataFrame, x: str, y: str, color: str | None = None) -> go.Figure:
    data = df[[c for c in [x, y, color] if c]].dropna()
    if len(data) > MAX_POINTS:
        data = data.sample(MAX_POINTS, random_state=0)
    fig = px.scatter(data, x=x, y=y, color=color, opacity=0.65, title=f"{y} vs {x}", color_discrete_sequence=PALETTE)
    xv, yv = data[x].astype(float), data[y].astype(float)
    if xv.nunique() > 1:
        slope, intercept = np.polyfit(xv, yv, 1)
        xs = np.linspace(xv.min(), xv.max(), 50)
        fig.add_trace(
            go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", name="trend", line=dict(color=ACCENT, width=2))
        )
    fig = _style(fig, 380)
    fig.update_layout(showlegend=bool(color))
    return fig


def group_box(df: pd.DataFrame, num: str, cat: str, max_groups: int = 15) -> go.Figure:
    data = df[[num, cat]].dropna()
    keep = data[cat].astype(str).value_counts().head(max_groups).index
    data = data[data[cat].astype(str).isin(keep)].assign(**{cat: lambda d: d[cat].astype(str)})
    order = data.groupby(cat)[num].median().sort_values(ascending=False).index.tolist()
    fig = px.box(
        data, x=cat, y=num, category_orders={cat: order}, color_discrete_sequence=[PRIMARY], title=f"{num} by {cat}"
    )
    return _style(fig, 380)


def crosstab_bars(table: pd.DataFrame, a: str, b: str) -> go.Figure:
    share = table.div(table.sum(axis=1), axis=0) * 100
    long = share.reset_index().melt(id_vars=share.index.name or a, var_name=b, value_name="percent")
    fig = px.bar(
        long,
        x=share.index.name or a,
        y="percent",
        color=b,
        barmode="stack",
        labels={"percent": f"% of each {a} group"},
        title=f"Mix of {b} within each {a}",
        color_discrete_sequence=PALETTE,
    )
    fig = _style(fig, 380)
    fig.update_layout(showlegend=True)
    return fig


def trend_line(trend: dict, value_col: str, how: str) -> go.Figure:
    s = trend["series"]
    fig = px.line(
        x=s.index,
        y=s.values,
        markers=True,
        color_discrete_sequence=[PRIMARY],
        labels={"x": "", "y": f"{how} of {value_col}"},
        title=f"{value_col} over time ({how})",
    )
    return _style(fig, 340)


def cluster_scatter(df: pd.DataFrame, spec: dict) -> go.Figure:
    names = spec["names"]
    d = df.loc[names.index, [spec["x"], spec["y"]]].astype(float).assign(g=names)
    d = d.sample(MAX_POINTS, random_state=0) if len(d) > MAX_POINTS else d
    fig = go.Figure(
        [
            go.Scatter(
                x=g[spec["x"]],
                y=g[spec["y"]],
                mode="markers",
                name=n,
                marker=dict(color=PALETTE[i % len(PALETTE)], size=8, opacity=0.8),
            )
            for i, n in enumerate(spec["order"])
            for g in [d[d["g"] == n]]
        ]
    )
    fig.update_xaxes(title=nice(spec["x"]))
    fig.update_yaxes(title=nice(spec["y"]))
    fig = _style(fig, 340)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.25, yanchor="top", x=0, title=None))
    return fig


def ranked_bars(labels: list, values: list, name: str, hi: int = 0) -> go.Figure:
    colors = [PRIMARY if i == hi else MUTED for i in range(len(labels))]
    fig = go.Figure(go.Bar(x=values, y=[str(v) for v in labels], orientation="h", marker_color=colors))
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(title=name)
    return _style(fig, max(200, 30 * len(labels) + 70))


def share_table(df: pd.DataFrame, num: str, cat: str) -> tuple[pd.Series, pd.Series]:
    d, _ = _without_extreme(df[[num, cat]].dropna(), num)
    labels = d[cat].astype(str)
    value = (d.groupby(labels)[num].sum() / d[num].sum() * 100).sort_values(ascending=False)
    return (labels.value_counts(normalize=True) * 100)[value.index], value


def share_bars(df: pd.DataFrame, num: str, cat: str) -> go.Figure:
    rows, value = share_table(df, num, cat)
    order = value.index
    fig = go.Figure(
        [
            go.Bar(name="Share of rows", y=order, x=rows[order], orientation="h", marker_color=MUTED),
            go.Bar(name=f"Share of {num}", y=order, x=value[order], orientation="h", marker_color=PRIMARY),
        ]
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(ticksuffix="%")
    fig = _style(fig, max(240, 44 * len(order) + 80))
    fig.update_layout(
        showlegend=True, legend=dict(orientation="h", y=-0.18, yanchor="top", x=0, title=None, traceorder="normal")
    )
    return fig


def strip(s: pd.Series, name: str) -> go.Figure:
    x = s.dropna().astype(float)
    top = x.idxmax()
    rest = x.drop(top)
    rest = rest.sample(MAX_POINTS, random_state=0) if len(rest) > MAX_POINTS else rest
    jitter = np.random.default_rng(0).uniform(-1, 1, len(rest))
    fig = go.Figure(
        [
            go.Scatter(x=rest, y=jitter, mode="markers", marker=dict(color=PRIMARY, opacity=0.4, size=7), name=name),
            go.Scatter(x=[x[top]], y=[0], mode="markers", marker=dict(color=ACCENT, size=15), name="Largest"),
        ]
    )
    fig.update_yaxes(visible=False, range=[-3, 3])
    fig.update_xaxes(title=name)
    return _style(fig, 200)


def for_column(df: pd.DataFrame, profiles: dict, col: str) -> go.Figure | None:
    kind, summ = profiles[col].kind, summarize_column(df[col], profiles[col])
    if not summ:
        return None
    return {
        "numeric": lambda: histogram(df[col], col, summ),
        "categorical": lambda: category_bars(summ, col),
        "boolean": lambda: boolean_bar(summ, col),
        "datetime": lambda: timeline(summ, col),
        "text": lambda: word_bars(summ, col) if summ["top_words"] else None,
    }[kind]()


def _without_extreme(d: pd.DataFrame, *cols: str) -> tuple[pd.DataFrame, str]:
    """Drop a single extreme value that would flatten the chart."""
    from .insights import extreme_value

    note = ""
    for c in cols:
        ext = extreme_value(d[c]) if pd.api.types.is_numeric_dtype(d[c]) else None
        if ext:
            d, note = d[~(d[c] >= ext[0])], f"One extreme {c} is not shown"
    return d, note


def from_spec(spec: dict, df: pd.DataFrame, gdf: pd.DataFrame, profiles: dict) -> go.Figure | None:
    """Build the chart described by a finding or answer."""
    kind, note = spec.get("type"), ""
    if kind == "scatter":
        d, note = _without_extreme(df, spec["x"], spec["y"])
        fig = scatter(d, spec["x"], spec["y"])
    elif kind == "box":
        d, note = _without_extreme(gdf, spec["num"])
        fig = group_box(d, spec["num"], spec["cat"])
    elif kind == "crosstab":
        d = gdf[[spec["a"], spec["b"]]].dropna().astype(str)
        fig = crosstab_bars(pd.crosstab(d[spec["a"]], d[spec["b"]]), spec["a"], spec["b"])
    elif kind == "trend":
        t = time_trend(df, spec["date"], spec["value"], spec["how"])
        fig = trend_line(t, spec["value"], spec["how"]) if t else None
    elif kind == "share":
        fig = share_bars(gdf, spec["num"], spec["cat"])
    elif kind == "strip":
        fig = strip(df[spec["col"]], spec["col"])
    elif kind == "bars":
        fig = ranked_bars(spec["labels"], spec["values"], spec["name"], spec.get("hi", 0))
    elif kind == "clusters":
        fig = cluster_scatter(df, spec)
    elif kind == "column":
        fig = for_column(df, profiles, spec["col"])
    else:
        fig = None
    if fig is not None:
        fig.update_layout(
            title=None,
            height=420 if kind == "clusters" else min(fig.layout.height or 280, 290),
            margin=dict(l=8, r=8, t=8, b=8),
        )
        if kind == "column":
            fig.update_layout(margin_t=34)
        if note:
            fig.update_xaxes(title=f"{fig.layout.xaxis.title.text}<br><sup>{note}</sup>")
    return fig
