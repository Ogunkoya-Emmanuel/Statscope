"""PDF report."""

from __future__ import annotations

import re
import textwrap
from datetime import datetime
from io import BytesIO

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, MaxNLocator
from reportlab.graphics.shapes import Drawing, Rect
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .analysis import fmt_num, nice, time_trend
from .charts import _without_extreme, share_table

matplotlib.use("Agg")

MAX_COLUMNS = 24

_FONT, _FONT_BOLD = "Helvetica", "Helvetica-Bold"


def _register_fonts():
    # Helvetica has no naira sign
    global _FONT, _FONT_BOLD
    try:
        regular = font_manager.findfont("DejaVu Sans", fallback_to_default=False)
        bold = font_manager.findfont(
            font_manager.FontProperties(family="DejaVu Sans", weight="bold"), fallback_to_default=False
        )
        pdfmetrics.registerFont(TTFont("DejaVu", regular))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", bold))
        registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu", boldItalic="DejaVu-Bold")
        _FONT, _FONT_BOLD = "DejaVu", "DejaVu-Bold"
    except Exception:
        pass


_register_fonts()


def _md(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return text.replace("`", "")


def _fig_to_image(fig, width_cm: float = 15) -> Image:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = Image(buf)
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width_cm * cm, width_cm * cm * ratio
    return img


GREEN, AMBER, MUTED = "#12865f", "#e39a0b", "#a9b8b0"
PALETTE = [GREEN, AMBER, "#7b4a9e", "#3a86c8", "#d0544a", "#6b7f2a", "#c06a9b", "#5d6b76"]


def _wrap(text, width: int = 22) -> str:
    return "\n".join(textwrap.wrap(str(text), width)) or str(text)


def _axes(w: float = 6.6, h: float = 2.7):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    return fig, ax


def _big(ax, axis: str = "x"):
    getattr(ax, f"{axis}axis").set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:,.0f}" if abs(v) >= 1000 else f"{v:g}")
    )


def _hbars(labels, values, name, hi=0, colors_=None):
    fig, ax = _axes(6.6, max(1.5, 0.3 * len(labels) + 0.7))
    cols = colors_ or [GREEN if i == hi else MUTED for i in range(len(labels))]
    ax.barh([_wrap(v, 28) for v in labels][::-1], list(values)[::-1], color=cols[::-1])
    ax.set_xlabel(name, fontsize=8)
    _big(ax)
    return fig


def finding_figure(spec: dict, df, gdf):
    """Matplotlib version of a finding chart."""
    kind = spec.get("type")
    if kind in ("scatter", "clusters"):
        x, y = spec["x"], spec["y"]
        d, note = _without_extreme(df, x, y)
        d = d[[x, y]].dropna().astype(float)
        fig, ax = _axes(6.6, 3.4 if kind == "clusters" else 2.7)
        if kind == "clusters":
            names = spec["names"].reindex(d.index)
            for i, n in enumerate(spec["order"]):
                g = d[names == n]
                ax.scatter(g[x], g[y], s=14, alpha=0.8, color=PALETTE[i % len(PALETTE)], label=n)
            ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
        else:
            g = d.sample(3000, random_state=0) if len(d) > 3000 else d
            ax.scatter(g[x], g[y], s=12, alpha=0.5, color=GREEN)
            if d[x].nunique() > 1:
                m, c = np.polyfit(d[x], d[y], 1)
                ends = np.array([d[x].min(), d[x].max()])
                ax.plot(ends, m * ends + c, color=AMBER, lw=2)
        ax.set_xlabel(nice(x) + (f" ({note.lower()})" if note else ""), fontsize=8)
        ax.set_ylabel(nice(y), fontsize=8)
        _big(ax), _big(ax, "y")
        return fig
    if kind == "box":
        num, cat = spec["num"], spec["cat"]
        d, note = _without_extreme(gdf, num)
        d = d[[num, cat]].dropna()
        d[cat] = d[cat].astype(str)
        d = d[d[cat].isin(d[cat].value_counts().index[:10])]
        order = d.groupby(cat)[num].median().sort_values().index
        fig, ax = _axes(6.6, max(1.6, 0.36 * len(order) + 0.8))
        bp = ax.boxplot(
            [d.loc[d[cat] == c, num].astype(float) for c in order],
            orientation="horizontal",
            patch_artist=True,
            widths=0.6,
            flierprops=dict(markersize=3),
            medianprops=dict(color="black"),
        )
        for b in bp["boxes"]:
            b.set(facecolor="#8fc7b0", edgecolor=GREEN)
        ax.set_yticks(range(1, len(order) + 1), [_wrap(c, 28) for c in order])
        ax.set_xlabel(nice(num) + (f" ({note.lower()})" if note else ""), fontsize=8)
        _big(ax)
        return fig
    if kind == "crosstab":
        d = gdf[[spec["a"], spec["b"]]].dropna().astype(str)
        t = pd.crosstab(d[spec["a"]], d[spec["b"]], normalize="index") * 100
        t = t.loc[d[spec["a"]].value_counts().index[:10], d[spec["b"]].value_counts().index[:8]]
        fig, ax = _axes(6.6, max(1.6, 0.36 * len(t) + 0.8))
        left = np.zeros(len(t))
        for i, c in enumerate(t):
            ax.barh(
                [_wrap(v, 28) for v in t.index], t[c], left=left, color=PALETTE[i % len(PALETTE)], label=_wrap(c, 18)
            )
            left += t[c].to_numpy()
        ax.invert_yaxis()
        ax.set_xlabel(f"% of each {nice(spec['a'])} group", fontsize=8)
        ax.legend(
            title=nice(spec["b"]),
            fontsize=7,
            title_fontsize=7,
            frameon=False,
            loc="center left",
            bbox_to_anchor=(1, 0.5),
        )
        return fig
    if kind == "trend":
        t = time_trend(df, spec["date"], spec["value"], spec["how"])
        if not t:
            return None
        fig, ax = _axes()
        ax.plot(t["series"].index, t["series"].values, color=GREEN, marker="o", ms=3)
        ax.set_ylabel(f"Typical {nice(spec['value'])}", fontsize=8)
        fig.autofmt_xdate()
        _big(ax, "y")
        return fig
    if kind == "share":
        rows, value = share_table(gdf, spec["num"], spec["cat"])
        fig, ax = _axes(6.6, max(1.8, 0.42 * len(rows) + 0.8))
        y = np.arange(len(rows))
        ax.barh(y - 0.2, rows, 0.38, color=MUTED, label="Share of rows")
        ax.barh(y + 0.2, value, 0.38, color=GREEN, label=f"Share of {nice(spec['num'])}")
        ax.set_yticks(y, [_wrap(v, 28) for v in rows.index])
        ax.invert_yaxis()
        ax.set_xlabel("%", fontsize=8)
        ax.legend(fontsize=7, frameon=False)
        return fig
    if kind == "strip":
        x = df[spec["col"]].dropna().astype(float)
        fig, ax = _axes(6.6, 1.3)
        rest = x.drop(x.idxmax())
        ax.scatter(rest, np.random.default_rng(0).uniform(-1, 1, len(rest)), s=10, alpha=0.35, color=GREEN)
        ax.scatter([x.max()], [0], s=70, color=AMBER)
        ax.set(yticks=[], ylim=(-3, 3))
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(nice(spec["col"]), fontsize=8)
        _big(ax)
        return fig
    if kind == "bars":
        return _hbars(spec["labels"], spec["values"], spec["name"], spec.get("hi", 0))
    return None


def _column_figure(s, prof, summ):
    if prof.kind == "numeric":
        fig, ax = _axes(4.2, 1.9)
        ax.hist(s.dropna().astype(float), bins=20, color=GREEN, edgecolor="white")
        ax.set_ylabel("Rows", fontsize=8)
        ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        _big(ax)
        return fig
    if prof.kind in ("categorical", "boolean"):
        t = (
            summ["top_counts"].head(6)
            if prof.kind == "categorical"
            else pd.Series({"Yes": summ["yes"], "No": summ["no"]})
        )
        fig, ax = _axes(4.2, 1.9)
        ax.barh([_wrap(v, 18) for v in t.index][::-1], t.values[::-1], color=GREEN)
        ax.set_xlabel("Rows", fontsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        return fig
    return None


def _column_line(prof, summ) -> str:
    f = lambda v: fmt_num(v, prof)
    if prof.kind == "numeric":
        return (
            f"Typical value **{f(summ['median'])}**. The middle half are {f(summ['q1'])} to {f(summ['q3'])}, "
            f"and all values are {f(summ['min'])} to {f(summ['max'])}."
        )
    if prof.kind == "categorical":
        return f"**{summ['unique']}** groups. The most common is **{summ['mode']}** ({summ['mode_pct']:.0f}%)."
    return summ["insight"]


def _logo() -> Drawing:
    d = Drawing(26, 26)
    for x, h, c in ((1, 17, "#12865f"), (9.5, 25, "#d0544a"), (18, 12, "#3a86c8")):
        d.add(Rect(x, 0, 6.5, h, fillColor=colors.HexColor(c), strokeColor=None))
    return d


def build_pdf(
    dataset_name: str, about: str, ov: dict, quality: dict, profiles: dict, df, gdf, summaries: dict, cards: list[tuple]
) -> bytes:
    base = getSampleStyleSheet()["BodyText"]
    body = ParagraphStyle("body", parent=base, fontName=_FONT, fontSize=10, leading=14.5, spaceAfter=3)
    lead = ParagraphStyle(
        "lead",
        parent=body,
        fontSize=10.5,
        leading=16,
        backColor=colors.HexColor("#eef5f1"),
        borderPadding=9,
        spaceBefore=12,
        spaceAfter=16,
    )
    name = ParagraphStyle("name", parent=body, fontName=_FONT_BOLD, fontSize=24, leading=28)
    h2 = ParagraphStyle("h2", parent=body, fontName=_FONT_BOLD, fontSize=15, leading=19, spaceBefore=14, spaceAfter=6)
    h3 = ParagraphStyle("h3", parent=body, fontName=_FONT_BOLD, fontSize=11.5, leading=15, spaceBefore=6)
    warn = ParagraphStyle(
        "warn",
        parent=body,
        fontSize=9.5,
        leading=13.5,
        backColor=colors.HexColor("#fdf4e0"),
        borderPadding=5,
        leftIndent=5,
        rightIndent=5,
        spaceBefore=6,
        spaceAfter=8,
    )
    small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=12, textColor=colors.HexColor("#4c6357"))
    width = A4[0] - 4 * cm

    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.7 * cm,
        bottomMargin=1.7 * cm,
        title=f"Statscope report: {dataset_name}",
    )
    head = Table([[_logo(), Paragraph("Statscope", name)]], colWidths=[1.25 * cm, width - 1.25 * cm])
    head.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    cell = lambda t: Paragraph(
        _md(str(t)), ParagraphStyle("cell", parent=small, textColor=colors.black, fontSize=8, leading=11)
    )
    grid = TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef5f1")),
            ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#cfdcd5")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]
    )

    els = [
        head,
        Paragraph(
            _md(
                f"**{dataset_name}**, {ov['rows']:,} rows and {ov['columns']} columns. Created {datetime.now():%d %b %Y}."
            ),
            body,
        ),
        Paragraph(_md(about), lead),
        Paragraph("Key findings", h2),
    ]
    if not cards:
        els.append(Paragraph("No reliable patterns were found. These columns may simply not be linked.", body))
    for f, ai in cards:
        part = [Paragraph(_md((ai or {}).get("headline") or f.headline or f.text), h3)]
        if ai or f.headline:
            part.append(Paragraph(_md(f.text), body))
        if ai and ai["meaning"]:
            part.append(Paragraph(_md(ai["meaning"]), body))
        fig = finding_figure(f.chart, df, gdf)
        if fig is not None:
            part.append(_fig_to_image(fig, 13.5))
        if f.table is not None:
            cols = [cell(f"**{c}**") for c in f.table.columns]
            share = [5, 1.3] + [2.6] * (len(cols) - 3) + [4.5]
            t = Table(
                [cols] + [[cell(v) for v in r] for r in f.table.to_numpy()],
                colWidths=[width * w / sum(share) for w in share],
            )
            t.setStyle(grid)
            part += [t, Spacer(1, 5)]
        part.append(Paragraph(_md(f"**{f.trust.level.capitalize()} evidence.** {f.trust.reason}"), small))
        for t in (f.traps + ([ai["caution"]] if ai and ai["caution"] else []))[:3]:
            part.append(Paragraph(_md(f"**Watch out.** {t}"), warn))
        use = (ai or {}).get("next_step") or f.use
        if use:
            part.append(Paragraph(_md(f"**What to do:** {use}"), body))
        els.append(KeepTogether(part + [Spacer(1, 12)]))
    if cards:
        els.append(Paragraph("A link between two columns does not prove that one causes the other.", small))

    q = [Paragraph("Data check", h2)]
    if not quality["issues"] and not quality["missing"]:
        q.append(Paragraph("No empty cells, duplicates or obvious mistakes were found.", body))
    q += [Paragraph("• " + _md(i["text"]), body) for i in quality["issues"]]
    if quality["missing"]:
        q.append(
            Paragraph(
                _md(
                    "Empty cells: "
                    + ", ".join(
                        f"**{nice(m['column'])}** {m['pct']:.0f}%"
                        if m["pct"] >= 1
                        else f"**{nice(m['column'])}** under 1%"
                        for m in quality["missing"][:15]
                    )
                    + "."
                ),
                body,
            )
        )
    els.append(KeepTogether(q[:6]))
    els += q[6:]

    cells = []
    for col, summ in list(summaries.items())[:MAX_COLUMNS]:
        prof = profiles[col]
        c = [Paragraph(_md(nice(col)), h3), Paragraph(_md(_column_line(prof, summ)), small)]
        fig = _column_figure(df[col], prof, summ)
        cells.append(c + ([_fig_to_image(fig, 7.6)] if fig is not None else []))
    lines = [
        Table(
            [[a, b]],
            colWidths=[width / 2] * 2,
            style=TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]),
        )
        for a, b in zip(cells[::2], cells[1::2] + [""] * (len(cells) % 2))
    ]
    if lines:
        els.append(KeepTogether([Paragraph("Each column", h2), lines[0]]))
        els += lines[1:]
    if len(summaries) > MAX_COLUMNS:
        els.append(Paragraph(f"Only the first {MAX_COLUMNS} columns are shown.", small))

    def footer(canvas, d):
        canvas.setFont(_FONT, 8)
        canvas.setFillColor(colors.HexColor("#4c6357"))
        canvas.drawString(2 * cm, 1 * cm, "Made with Statscope")
        canvas.drawRightString(A4[0] - 2 * cm, 1 * cm, f"Page {d.page}")

    doc.build(els, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
