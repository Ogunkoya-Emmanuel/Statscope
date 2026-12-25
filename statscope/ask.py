"""Turn a question into a plan and run it."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import get_close_matches

import numpy as np
import pandas as pd

from . import analysis as an
from . import insights as ins
from .types import KIND_LABELS, ColumnProfile, name_tokens

ANALYSES = ["relationship", "drivers", "ranking", "trend", "summary", "unsupported"]
AGGS = ["median", "mean", "sum", "count"]
OPS = ["equals", "above", "below"]
ASKABLE = ("numeric", "categorical", "boolean", "datetime")
FILLER = {"per", "has", "is", "of", "the", "in", "on", "day", "no", "and", "to", "a", "date"}
SYNONYMS = {
    "grades": "cgpa",
    "grade": "cgpa",
    "performance": "cgpa",
    "perform": "cgpa",
    "performing": "cgpa",
    "results": "cgpa",
    "sales": "total",
    "revenue": "total",
    "money": "total",
    "sex": "gender",
    "girls": "gender",
    "boys": "gender",
    "women": "gender",
    "men": "gender",
    "faculty": "department",
    "earn": "income",
    "earns": "income",
    "earning": "income",
    "rich": "income",
    "sell": "total",
    "sells": "total",
    "sold": "total",
    "older": "age",
    "younger": "age",
    "old": "age",
    "young": "age",
}


class AskError(Exception):
    pass


@dataclass
class Answer:
    text: str
    plan: str
    trust: ins.Trust | None = None
    traps: list[str] = field(default_factory=list)
    chart: dict = field(default_factory=dict)
    table: pd.DataFrame | None = None
    technical: str = ""

    def facts(self) -> str:
        parts = [self.plan, self.text, *(self.traps), self.trust.reason if self.trust else ""]
        if self.table is not None:
            parts.append(self.table.head(12).to_csv(index=False))
        return "\n".join(p for p in parts if p)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def stem(w: str) -> str:
    if w.endswith("ies") and len(w) > 5:
        return w[:-3] + "y"
    for end in ("ing", "ed", "es", "s"):
        if w.endswith(end) and len(w) - len(end) >= 4:
            return w[: -len(end)]
    return w


def match_columns(question: str, profiles) -> list[str]:
    """Columns mentioned in the question, in order."""
    cols = {
        c: [t for t in name_tokens(c) if t not in FILLER] or name_tokens(c)
        for c, p in profiles.items()
        if p.kind in ASKABLE
    }
    vocab = {t for ts in cols.values() for t in ts}
    # "over time" means dates, not a column with "time" in its name
    words = _words(re.sub(r"\bover (the )?(time|years?|months?)\b", " ", question.lower()))
    hits = []
    for w in words:
        options = [w, w.rstrip("s"), SYNONYMS.get(w, w)]
        tok = next((o for o in options if o in vocab), None) or next(
            (t for t in sorted(vocab) if stem(t) == stem(w)), None
        )
        if tok is None and len(w) >= 5:
            tok = next(iter(get_close_matches(w, vocab, 1, 0.85)), None)
        hits.append(tok)
    found = []
    for tok in hits:
        if tok:
            best = max(
                (c for c in cols if tok in cols[c]), key=lambda c: sum(t in hits for t in cols[c]) / len(cols[c])
            )
            if best not in found:
                found.append(best)
    return found


def guess_plan(question: str, profiles) -> dict:
    """Keyword fallback used when Gemini is unavailable."""
    q, words = question.lower(), set(_words(question))
    cols = match_columns(question, profiles)
    kind = lambda c: profiles[c].kind
    nums = [c for c in cols if kind(c) == "numeric"]
    cats = [c for c in cols if kind(c) in ("categorical", "boolean")]
    dates = [c for c, p in profiles.items() if p.kind == "datetime"]
    plan = {"analysis": "unsupported", "columns": cols, "agg": "median", "filter": None, "reason": ""}

    if words & {"average", "mean"}:
        plan["agg"] = "mean"
    if (
        nums
        and (ins.is_additive(nums[0]) or words & {"sum", "altogether"})
        and not words & {"average", "mean", "typical", "median"}
    ):
        plan["agg"] = "sum"
    if (
        dates
        and nums
        and (words & {"trend", "month", "monthly", "year", "time", "changed", "growing", "rising", "falling"})
        and not cats
        and len(nums) == 1
    ):
        return {**plan, "analysis": "trend", "columns": [dates[0], nums[0]]}
    if cats and words & {
        "which",
        "who",
        "highest",
        "lowest",
        "most",
        "least",
        "top",
        "best",
        "worst",
        "rank",
        "common",
        "popular",
        "more",
        "less",
    }:
        if nums:
            return {**plan, "analysis": "ranking", "columns": [cats[0], nums[0]]}
        if len(cats) == 1:
            return {**plan, "analysis": "ranking", "columns": [cats[0]], "agg": "count"}
    if len(nums) >= 2 and not cats and words & {"group", "groups", "which", "who", "bracket", "range", "band"}:
        before = match_columns(" ".join(re.findall(r"(\w+)\s+(?:groups?|bracket|range|band)", q)), profiles)
        group = next((c for c in before if c in nums), None) or next(
            (c for c in nums if not ins.is_outcome(c)), nums[0]
        )
        value = next(c for c in nums if c != group)
        agg = (
            "mean"
            if words & {"average", "mean"}
            else "sum"
            if ins.is_additive(value) and words & {"total", "sum"}
            else "median"
        )
        return {**plan, "analysis": "ranking", "columns": [group, value], "agg": agg}
    if len(cols) == 1 and (
        words
        & {
            "affects",
            "affect",
            "influences",
            "influence",
            "drives",
            "explains",
            "factors",
            "matters",
            "predicts",
            "linked",
            "related",
            "causes",
        }
    ):
        return {**plan, "analysis": "drivers"}
    if len(cols) >= 2:
        return {**plan, "analysis": "relationship", "columns": cols[:2]}
    if len(cols) == 1:
        return {**plan, "analysis": "summary"}
    return {**plan, "reason": "none of the words match a column"}


def _number(v) -> float:
    try:
        return float(re.sub(r"[^\d.\-]", "", str(v)))
    except ValueError as e:
        raise AskError(f"'{v}' is not a number, so it can't be used as a cut-off.") from e


def apply_filter(gdf: pd.DataFrame, profiles, flt: dict | None) -> tuple[pd.DataFrame, str]:
    if not flt or not flt.get("column"):
        return gdf, ""
    c, op, v = flt["column"], flt.get("op"), flt.get("value")
    if c not in gdf or op not in OPS:
        raise AskError("That filter doesn't match a column in your data.")
    if op == "equals":
        mask = (
            gdf[c] == _number(v)
            if profiles[c].kind == "numeric"
            else gdf[c].astype(str).str.lower() == str(v).strip().lower()
        )
        words = f"where {c} is {v}"
    elif profiles[c].kind == "datetime":
        when = pd.to_datetime(v, errors="coerce")
        if pd.isna(when):
            raise AskError(f"'{v}' is not a date I can read.")
        mask, words = (
            (gdf[c] > when, f"with {c} after {v}") if op == "above" else (gdf[c] < when, f"with {c} before {v}")
        )
    elif profiles[c].kind == "numeric":
        n = _number(v)
        mask, words = (gdf[c] > n, f"with {c} above {v}") if op == "above" else (gdf[c] < n, f"with {c} below {v}")
    else:
        raise AskError(f"{c} is not a number or date, so it has no 'above' or 'below'.")
    out = gdf[mask.fillna(False).astype(bool)]
    if out.empty:
        raise AskError(f"No rows match: {words}.")
    return out, f", using only the {len(out):,} rows {words}"


def run_plan(plan: dict, df: pd.DataFrame, profiles, method: str = "spearman") -> Answer:
    """Validate a plan and compute the answer."""
    kind_of = {c: p.kind for c, p in profiles.items()}
    what, cols = plan.get("analysis"), list(dict.fromkeys(plan.get("columns") or []))
    askable = [c for c in kind_of if kind_of[c] in ASKABLE]
    if what not in ANALYSES or what == "unsupported" or any(c not in kind_of for c in cols) or not cols:
        raise AskError(
            "I can't answer that from this data. Name one or two of your columns, for example: "
            + ", ".join(askable[:6])
            + "."
        )
    bad = [c for c in cols if kind_of[c] not in ASKABLE]
    if bad:
        raise AskError(f"{bad[0]} is {KIND_LABELS[kind_of[bad[0]]].lower()}, which can't be compared.")
    gdf, only = apply_filter(ins.as_groups(df, profiles), profiles, plan.get("filter"))
    agg = plan.get("agg") if plan.get("agg") in AGGS else "median"

    if what == "relationship" and len(cols) >= 2:
        f = ins.compare(gdf, profiles, cols[0], cols[1], method, ins.context_for(gdf, profiles))
        if not f:
            raise AskError(f"There are too few usable rows to compare {cols[0]} with {cols[1]}.")
        return Answer(f.text, f"Compared {cols[0]} with {cols[1]}{only}", f.trust, f.traps, f.chart, None, f.technical)
    if what == "drivers":
        return _drivers(gdf, profiles, cols[0], only, method)
    if what == "ranking":
        return _ranking(gdf, profiles, cols, agg, only)
    if what == "trend":
        return _trend(gdf, profiles, cols, agg, only)
    return _summary(gdf, profiles, cols[0], only)


def _drivers(gdf, profiles, target, only, method) -> Answer:
    ctx = ins.context_for(gdf, profiles)
    everything = [target] + [c for c in ctx["cats"] + ctx["nums"] if c != target]
    repeats = ins.same_information(gdf, everything)
    found = [ins.compare(gdf, profiles, target, c, method, ctx) for c in everything[1:] if c not in repeats]
    found = [f for f in found if f]
    if not found:
        raise AskError(f"There is nothing to compare {target} with.")
    qs = ins.false_discovery([f.p for f in found])
    arithmetic = lambda f: any("arithmetic" in t for t in f.traps)
    good = sorted(
        [f for f, q in zip(found, qs) if q < 0.05 and f.effect >= 0.1 and not arithmetic(f)], key=lambda f: -f.effect
    )
    plan = f"Checked every other column for a link with {target}{only}"
    if not good:
        return Answer(
            f"No other column has a reliable link with **{an.nice(target)}**.",
            plan,
            ins.Trust("moderate", f"{len(found)} columns were checked and none passed the test for luck."),
        )
    other = lambda f: next(c for c in f.columns if c != target)
    size = lambda e: "large" if e >= 0.5 else "medium" if e >= 0.3 else "small"
    names = [f"**{an.nice(other(f))}**" for f in good[:3]]
    rest = f", followed by {' and '.join(names[1:])}" if len(names) > 1 else ""
    top = good[0]
    table = pd.DataFrame(
        [
            {
                "Column": other(f),
                "Size of link": size(f.effect),
                "Evidence": f.trust.level,
                "What it looks like": f.text.replace("**", ""),
            }
            for f in good
        ]
    )
    return Answer(
        f"{names[0]} has the strongest link with **{an.nice(target)}**{rest}. {top.text}",
        plan,
        top.trust,
        top.traps
        + ["A link is not proof of cause, and each column was checked on its own."]
        + (
            [
                f"Left out {', '.join(other(f) for f in found if arithmetic(f))}, because {target} is calculated from them."
            ]
            if any(arithmetic(f) for f in found)
            else []
        ),
        top.chart,
        table,
        top.technical,
    )


def bands(s: pd.Series) -> pd.Series:
    """Cut a numeric column into round ranges."""
    x = s.dropna().astype(float)
    if x.nunique() <= 8 and np.isclose(x, x.round()).all():
        vals = sorted(x.unique())
        return pd.Series(
            pd.Categorical(s.astype(float).map({v: f"{v:.0f}" for v in vals}), [f"{v:.0f}" for v in vals]),
            index=s.index,
        )
    raw = (x.max() - x.min()) / 5
    if not raw > 0:
        raise AskError("Every value is the same, so there are no groups to compare.")
    size = 10 ** np.floor(np.log10(raw))
    step = min((m * size for m in (1, 2, 5, 10)), key=lambda v: abs(np.log(v / raw)))
    edges = np.arange(np.floor(x.min() / step), np.floor(x.max() / step) + 2) * step
    whole = bool(np.isclose(x, x.round()).all()) and step >= 1
    f = lambda v: f"{v:,.0f}" if step >= 1 else f"{v:.10g}"
    names = [
        f(a) if whole and step == 1 else f"{f(a)} to {f(b - 1 if whole else b)}" for a, b in zip(edges[:-1], edges[1:])
    ]
    return pd.cut(s.astype(float), edges, right=False, labels=names)


def _ranking(gdf, profiles, cols, agg, only) -> Answer:
    cat = next((c for c in cols if profiles[c].kind in ("categorical", "boolean")), None)
    num = next((c for c in cols if profiles[c].kind == "numeric"), None)
    order = None
    nums = [c for c in cols if profiles[c].kind == "numeric"]
    if cat is None and nums:
        cat = nums[0]
        num = nums[1] if len(nums) > 1 else None
        cut = bands(gdf[cat])
        order = list(cut.cat.categories)
        gdf = gdf.assign(**{cat: cut.astype("object")})
        profiles = {**profiles, cat: ColumnProfile(cat, "categorical", "bands")}
    if cat is None:
        raise AskError("Ranking needs a column of groups, such as a department or a state.")
    if num is None or agg == "count":
        counts = gdf[cat].dropna().astype(str).value_counts()
        if counts.empty:
            raise AskError(f"{cat} has no values to count.")
        table = pd.DataFrame(
            {cat: counts.index, "Rows": counts.values, "Share": [f"{v:.0f}%" for v in counts / counts.sum() * 100]}
        )
        return Answer(
            f"**{counts.index[0]}** is the most common **{an.nice(cat)}**, with **{counts.iloc[0]:,}** rows "
            f"({counts.iloc[0] / counts.sum() * 100:.0f}%).",
            f"Counted the rows in each {cat} group{only}",
            ins.Trust("strong", "Counted directly from your data, not estimated."),
            chart={
                "type": "bars",
                "labels": counts.index[:15].tolist(),
                "values": counts.values[:15].tolist(),
                "name": "Rows",
            },
            table=table,
        )
    d = gdf[[cat, num]].dropna()
    g = d.groupby(d[cat].astype(str))[num]
    res = pd.DataFrame({"v": g.agg(agg), "n": g.size()})
    res = res[res["n"] >= (1 if agg == "sum" else 5 if order else 3)].sort_values("v", ascending=False)
    if len(res) < 2:
        raise AskError(f"There are not enough {cat} groups to rank.")
    f = lambda v: an.fmt_num(float(v), profiles[num])
    word = {"median": "typical", "mean": "average", "sum": "combined"}[agg]
    table = pd.DataFrame({cat: res.index, f"{word.capitalize()} {num}": res["v"].map(f), "Rows": res["n"]})
    traps, trust, tech = [], ins.Trust("strong", "Added up directly from your data, not estimated."), ""
    if agg != "sum":
        test = ins.compare(gdf, profiles, num, cat)
        trust = test.trust if test else ins.Trust("weak", "Too few rows to test the difference.")
        tech = test.technical if test else ""
        if test and test.p >= 0.05:
            traps.append(
                "The differences between groups are small enough to be luck, so don't read much into the order."
            )
    if agg != "sum" and test and test.p < 0.05 and len(res) > 2:
        close = ins.too_close(d, num, cat, res.index[0], res.index[1])
        if close:
            traps.append(close)
    shown = res.loc[[o for o in order if o in res.index]] if order else res.head(15)
    ext = ins.extreme_value(d[num])
    if ext and agg != "median":
        who = d.loc[d[num] == ext[0], cat].iloc[0]
        traps.append(f"One value of {f(ext[0])} in **{who}** pushes that group up. Check whether it is a mistake.")
    if agg != "sum" and test and test.p >= 0.05:
        return Answer(
            f"There is no reliable difference in **{an.nice(num)}** between **{an.nice(cat)}** groups. "
            f"The {word} value runs from **{f(res['v'].iloc[-1])}** to **{f(res['v'].iloc[0])}**.",
            f"Compared {cat} groups by {word} {num}{only}",
            trust,
            traps,
            {
                "type": "bars",
                "labels": shown.index.tolist(),
                "values": shown["v"].tolist(),
                "name": f"{word.capitalize()} {an.nice(num)}",
                "hi": -1,
            },
            table,
            tech,
        )
    return Answer(
        f"**{res.index[0]}** has the highest {word} **{an.nice(num)}** (**{f(res['v'].iloc[0])}**). "
        f"**{res.index[-1]}** has the lowest (**{f(res['v'].iloc[-1])}**).",
        f"Ranked {cat} groups by {word} {num}{only}",
        trust,
        traps,
        {
            "type": "bars",
            "labels": shown.index.tolist(),
            "values": shown["v"].tolist(),
            "name": f"{word.capitalize()} {an.nice(num)}",
            "hi": shown.index.get_loc(res.index[0]),
        },
        table,
        tech,
    )


def _trend(gdf, profiles, cols, agg, only) -> Answer:
    date = next((c for c in cols if profiles[c].kind == "datetime"), None) or next(
        (c for c, p in profiles.items() if p.kind == "datetime"), None
    )
    num = next((c for c in cols if profiles[c].kind == "numeric"), None)
    if not date or not num:
        raise AskError("A trend needs a date column and a number column.")
    f = ins.trend(gdf, profiles, date, num)
    if not f:
        raise AskError("There are not enough dates to show a trend.")
    return Answer(f.text, f"Followed the typical {num} over {date}{only}", f.trust, f.traps, f.chart, None, f.technical)


def _summary(gdf, profiles, col, only) -> Answer:
    p = profiles[col]
    s = gdf[col]
    if s.dropna().empty:
        raise AskError(f"{col} has no values to describe.")
    if p.kind == "boolean":
        s = s.map({"Yes": True, "No": False}).astype("boolean")
    d = an.summarize_column(s, p, True)
    return Answer(
        d["insight"],
        f"Described {col}{only}",
        ins.Trust("strong", "Read directly from your data, not estimated."),
        chart={"type": "column", "col": col},
    )


def suggest_questions(profiles, findings) -> list[str]:
    nums = [c for c, p in profiles.items() if p.kind == "numeric"]
    cats = [c for c, p in profiles.items() if p.kind == "categorical"]
    dates = [c for c, p in profiles.items() if p.kind == "datetime"]
    from .about import main_outcome

    main = main_outcome(profiles) or (nums[0] if nums else None)
    out = []
    if main:
        out.append(f"What affects {an.short(main)}?")
        linked = next((c for f in findings if main in f.columns for c in f.columns if c in cats), None)
        if cats:
            g = an.short(linked or cats[0])
            out.append(
                f"Which {g} has the highest {an.short(main)}?"
                if profiles[main].kind == "numeric"
                else f"Is {an.short(main)} linked to {g}?"
            )
        other = next((c for c in nums if c != main and not ins.is_outcome(c)), None)
        if other and profiles[main].kind == "numeric":
            out.append(f"Which {an.short(other)} group has the highest {an.short(main)}?")
        if dates:
            out.append(f"How has {an.short(main)} changed over time?")
    elif cats:
        out.append(f"Which {cats[0]} is most common?")
    return out[:4]
