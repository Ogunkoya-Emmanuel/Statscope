"""Column summaries, quality checks and statistical tests."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats

from .types import ColumnProfile, columns_of

# larger files are sampled
MAX_ROWS_FOR_TESTS = 50_000

STOPWORDS = set(
    """a an the and or but if of to in on at for with by from is are was were be been
it this that these those i you he she we they my your our their me him her them as not no so very
just too than then there here have has had do does did will would can could should about into over
""".split()
)


def fmt_num(x: float, prof: ColumnProfile | None = None, decimals: int = 2) -> str:
    """Format a number with separators and its currency or percent sign."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    ax = abs(x)
    if ax >= 1000 or float(x).is_integer():
        s = f"{x:,.0f}"
    elif ax >= 1:
        s = f"{x:,.{decimals}f}"
    else:
        s = f"{x:.{max(decimals, 3)}g}"
    if prof is not None and prof.is_currency:
        return f"-{prof.currency_symbol}{s.lstrip('-')}" if x < 0 else f"{prof.currency_symbol}{s}"
    if prof is not None and prof.is_percent:
        return f"{s}%"
    return s


def nice(col: str) -> str:
    """study_hours_per_day -> study hours per day"""
    s = re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", " ", str(col)).replace("_", " ")
    return re.sub(r"\s+", " ", s).strip() or str(col)


def short(col: str) -> str:
    """Like nice(), without the unit in brackets."""
    return re.sub(r"\s*\(.*?\)", "", nice(col)).strip() or nice(col)


def pct(part: float, whole: float) -> float:
    return 100.0 * part / whole if whole else 0.0


def strength_word(r: float) -> str:
    a = abs(r)
    if a >= 0.7:
        return "strong"
    if a >= 0.4:
        return "moderate"
    if a >= 0.2:
        return "weak"
    return "very weak / none"


def overview(raw: pd.DataFrame, df: pd.DataFrame, profiles: dict[str, ColumnProfile]) -> dict:
    counts = Counter(p.kind for p in profiles.values())
    date_cols = columns_of(profiles, "datetime")
    date_range = None
    if date_cols:
        d = df[date_cols[0]].dropna()
        if len(d):
            date_range = (date_cols[0], d.min(), d.max())
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "kind_counts": dict(counts),
        "missing_cells": int(df.isna().sum().sum()),
        "missing_pct": pct(df.isna().sum().sum(), df.size),
        "duplicate_rows": int(raw.duplicated().sum()),
        "memory_mb": raw.memory_usage(deep=True).sum() / 1e6,
        "date_range": date_range,
    }


def quality_report(raw: pd.DataFrame, df: pd.DataFrame, profiles: dict[str, ColumnProfile]) -> dict:
    n = len(df)
    missing = [
        {"column": c, "count": int(df[c].isna().sum()), "pct": pct(df[c].isna().sum(), n)}
        for c in df.columns
        if df[c].isna().any()
    ]
    missing.sort(key=lambda m: -m["count"])

    issues: list[dict] = []
    dup = int(raw.duplicated().sum())
    if dup:
        issues.append(
            {
                "level": "warning",
                "text": f"**{dup:,}** row(s) are exact duplicates of another row. "
                "They may be double entries and can distort counts and averages.",
            }
        )
    for c, p in profiles.items():
        if p.kind == "empty":
            issues.append({"level": "info", "text": f"**{c}** has no values at all."})
        elif p.kind == "constant":
            val = df[c].dropna().iloc[0]
            issues.append(
                {"level": "info", "text": f"**{c}** has the same value (`{val}`) in every row, so it tells us nothing."}
            )
        if p.unparsed_examples:
            issues.append(
                {
                    "level": "warning",
                    "text": f"**{c}** is mostly numbers but has some entries that are not: "
                    f"{', '.join(repr(x) for x in p.unparsed_examples[:3])}. Check for typing mistakes.",
                }
            )
    for c in columns_of(profiles, "categorical"):
        groups = inconsistent_labels(df[c])
        if groups:
            ex = "; ".join(" / ".join(repr(v) for v in g) for g in groups[:3])
            issues.append(
                {
                    "level": "warning",
                    "text": f"**{c}** has labels that look the same but are written "
                    f"differently ({ex}). They are being counted as different groups.",
                }
            )
    high_missing = [m for m in missing if m["pct"] >= 40]
    for m in high_missing:
        issues.append(
            {
                "level": "warning",
                "text": f"**{m['column']}** is {m['pct']:.0f}% empty, so results for it are unreliable.",
            }
        )

    return {
        "missing": missing,
        "rows_with_missing": int(df.isna().any(axis=1).sum()),
        "issues": issues,
    }


def inconsistent_labels(s: pd.Series) -> list[list[str]]:
    """Group labels that differ only by case or spacing."""
    values = s.dropna().astype(str).unique()
    groups: dict[str, list[str]] = {}
    for v in values:
        key = re.sub(r"\s+", " ", v.strip().lower())
        groups.setdefault(key, []).append(v)
    return [g for g in groups.values() if len(g) > 1]


def numeric_summary(s: pd.Series, prof: ColumnProfile, beginner: bool = True) -> dict:
    x = s.dropna().astype(float)
    n = len(x)
    q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = x[(x < lo) | (x > hi)]
    mean, std = x.mean(), x.std()
    skew = float(x.skew()) if n >= 8 else np.nan
    cv = std / abs(mean) if mean != 0 else np.nan

    normal_p = np.nan
    if 8 <= n:
        sample = x.sample(5000, random_state=0) if n > 5000 else x
        try:
            normal_p = float(stats.shapiro(sample).pvalue)
        except Exception:
            pass

    d = {
        "n": n,
        "missing": int(s.isna().sum()),
        "mean": mean,
        "median": med,
        "std": std,
        "min": x.min(),
        "max": x.max(),
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "skew": skew,
        "kurtosis": float(x.kurt()) if n >= 8 else np.nan,
        "cv": cv,
        "outlier_count": len(outliers),
        "outlier_low": max(lo, x.min()),
        "outlier_high": min(hi, x.max()),
        "outlier_examples": sorted(outliers.unique().tolist(), key=lambda v: -abs(v - med))[:5],
        "zeros": int((x == 0).sum()),
        "negatives": int((x < 0).sum()),
        "normal_p": normal_p,
        "sum": x.sum(),
    }
    d["insight"] = numeric_insight(prof.name, d, prof) if beginner else numeric_technical(d, prof)
    return d


def numeric_insight(name: str, d: dict, prof: ColumnProfile) -> str:
    f = lambda v: fmt_num(v, prof)
    parts = [
        f"A typical **{nice(name)}** is about **{f(d['median'])}** - half the values are below this and half above.",
        f"The middle half of the values sit between **{f(d['q1'])}** and **{f(d['q3'])}**; "
        f"the full range is {f(d['min'])} to {f(d['max'])}.",
    ]
    cv = d["cv"]
    if not np.isnan(cv) and d["min"] >= 0:
        if cv < 0.15:
            parts.append("Values are **very consistent** (they barely change from row to row).")
        elif cv < 0.5:
            parts.append("Values vary a **moderate** amount.")
        else:
            parts.append("Values vary **a lot** from row to row.")
    sk = d["skew"]
    if not np.isnan(sk):
        if sk > 1:
            parts.append(
                f"A few **unusually large** values pull the average up to {f(d['mean'])}, "
                "so the typical value above is a fairer summary than the average."
            )
        elif sk < -1:
            parts.append(
                f"A few **unusually small** values pull the average down to {f(d['mean'])}, "
                "so the typical value above is a fairer summary than the average."
            )
        elif abs(sk) < 0.5:
            parts.append(
                f"Values are spread fairly evenly on both sides, so the average ({f(d['mean'])}) is close to the typical value."
            )
    if d["outlier_count"]:
        parts.append(
            f"**{d['outlier_count']}** value(s) are far from the rest (possible outliers) - "
            "worth checking they are not typing mistakes."
        )
    if d["negatives"] and d["negatives"] < 0.05 * d["n"]:
        parts.append(f"{d['negatives']} value(s) are negative, which may be errors if this should never be below zero.")
    return " ".join(parts)


def numeric_technical(d: dict, prof: ColumnProfile) -> str:
    f = lambda v: fmt_num(v, prof)
    s = (
        f"n = {d['n']:,}, mean = {f(d['mean'])}, median = {f(d['median'])}, SD = {f(d['std'])}, "
        f"IQR = {f(d['q1'])} – {f(d['q3'])}, skewness = {d['skew']:.2f}, excess kurtosis = {d['kurtosis']:.2f}, "
        f"outliers (1.5×IQR rule) = {d['outlier_count']}."
    )
    if not np.isnan(d["normal_p"]):
        s += f" Shapiro–Wilk p = {d['normal_p']:.3g} " + (
            "(normality rejected at 5%)." if d["normal_p"] < 0.05 else "(no evidence against normality)."
        )
    return s


def categorical_summary(s: pd.Series, prof: ColumnProfile, beginner: bool = True, top: int = 10) -> dict:
    x = s.dropna().astype(str)
    counts = x.value_counts()
    n = len(x)
    top_counts = counts.head(top)
    other = int(counts.iloc[top:].sum())
    rare = int((counts / n < 0.01).sum()) if n else 0
    d = {
        "n": n,
        "missing": int(s.isna().sum()),
        "unique": int(counts.size),
        "top_counts": top_counts,
        "other_count": other,
        "mode": counts.index[0],
        "mode_pct": pct(counts.iloc[0], n),
        "rare": rare,
    }
    name = prof.name
    if beginner:
        parts = [f"**{nice(name)}** has **{d['unique']}** different values."]
        parts.append(f"The most common is **{d['mode']}** ({d['mode_pct']:.0f}% of rows).")
        if d["mode_pct"] > 60:
            parts.append("One group **dominates**, so comparisons with the other groups rest on few rows.")
        elif d["unique"] > 1 and counts.iloc[-1] / counts.iloc[0] > 0.7:
            parts.append("The groups are **fairly balanced** in size.")
        if rare:
            parts.append(f"{rare} value(s) appear in under 1% of rows.")
        if other:
            parts.append(f"The chart shows the top {top}; the other {d['unique'] - top} values are grouped as 'Other'.")
        d["insight"] = " ".join(parts)
    else:
        probs = counts / n
        entropy = float(-(probs * np.log2(probs)).sum())
        d["insight"] = (
            f"n = {n:,}, distinct = {d['unique']}, mode = {d['mode']} ({d['mode_pct']:.1f}%), "
            f"Shannon entropy = {entropy:.2f} bits (max {np.log2(max(d['unique'], 2)):.2f})."
        )
    return d


def boolean_summary(s: pd.Series, prof: ColumnProfile, beginner: bool = True) -> dict:
    x = s.dropna().astype(bool)
    n = len(x)
    yes = int(x.sum())
    d = {"n": n, "missing": int(s.isna().sum()), "yes": yes, "no": n - yes, "yes_pct": pct(yes, n)}
    d["insight"] = (
        f"**{d['yes_pct']:.0f}%** of rows are **Yes/True** for **{nice(prof.name)}** ({yes:,} yes, {n - yes:,} no)."
    )
    return d


def datetime_summary(s: pd.Series, prof: ColumnProfile, beginner: bool = True) -> dict:
    x = s.dropna().sort_values()
    n = len(x)
    span = x.max() - x.min()
    gaps = x.diff().dropna()
    median_gap = gaps[gaps > pd.Timedelta(0)].median() if len(gaps) else pd.NaT
    freq = guess_frequency(median_gap)
    period = pick_period(span)
    per_period = x.dt.to_period(period).value_counts().sort_index()
    weekday = (
        x.dt.day_name()
        .value_counts()
        .reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], fill_value=0)
    )
    has_time = bool((x.dt.hour != 0).any() or (x.dt.minute != 0).any())
    d = {
        "n": n,
        "missing": int(s.isna().sum()),
        "min": x.min(),
        "max": x.max(),
        "span_days": span.days,
        "frequency": freq,
        "period": period,
        "per_period": per_period,
        "weekday": weekday,
        "has_time": has_time,
        "busiest_day": weekday.idxmax() if weekday.sum() else None,
    }
    fmt = "%d %b %Y %H:%M" if has_time else "%d %b %Y"
    parts = [
        f"**{nice(prof.name)}** runs from **{x.min().strftime(fmt)}** to **{x.max().strftime(fmt)}** "
        f"({describe_span(span.days)})."
    ]
    if freq:
        parts.append(f"Entries are usually **{freq}**.")
    if d["busiest_day"] and weekday.max() > 1.3 * weekday.mean():
        parts.append(f"**{d['busiest_day']}** has the most entries.")
    d["insight"] = " ".join(parts)
    return d


def guess_frequency(gap) -> str:
    if gap is pd.NaT or pd.isna(gap):
        return ""
    days = gap / pd.Timedelta(days=1)
    for limit, word in [
        (1 / 24 * 1.5, "hourly"),
        (1.5, "daily"),
        (8, "weekly"),
        (35, "monthly"),
        (100, "quarterly"),
        (400, "yearly"),
    ]:
        if days <= limit:
            return word
    return ""


def pick_period(span: pd.Timedelta) -> str:
    days = span.days
    if days <= 3:
        return "h"
    if days <= 120:
        return "D"
    if days <= 3 * 365:
        return "M"
    return "Y"


def describe_span(days: int) -> str:
    if days < 1:
        return "less than a day"
    if days < 60:
        return f"{days} days"
    if days < 730:
        return f"about {days / 30.4:.0f} months"
    return f"about {days / 365.25:.1f} years"


def text_summary(s: pd.Series, prof: ColumnProfile, beginner: bool = True) -> dict:
    x = s.dropna().astype(str)
    words = x.str.lower().str.findall(r"[a-z']{3,}")
    counter = Counter(w for ws in words for w in ws if w not in STOPWORDS)
    d = {
        "n": len(x),
        "missing": int(s.isna().sum()),
        "avg_words": float(x.str.split().str.len().mean()),
        "avg_chars": float(x.str.len().mean()),
        "top_words": counter.most_common(15),
        "examples": x.sample(min(3, len(x)), random_state=0).tolist(),
    }
    top = ", ".join(f"'{w}'" for w, _ in d["top_words"][:5])
    d["insight"] = (
        f"**{nice(prof.name)}** contains written text - on average **{d['avg_words']:.0f} words** per entry. "
        + (f"The most used words are {top}." if top else "")
    )
    return d


def summarize_column(s: pd.Series, prof: ColumnProfile, beginner: bool = True) -> dict | None:
    fn = {
        "numeric": numeric_summary,
        "categorical": categorical_summary,
        "boolean": boolean_summary,
        "datetime": datetime_summary,
        "text": text_summary,
    }.get(prof.kind)
    return fn(s, prof, beginner) if fn else None


def _sample(df: pd.DataFrame) -> pd.DataFrame:
    return df.sample(MAX_ROWS_FOR_TESTS, random_state=0) if len(df) > MAX_ROWS_FOR_TESTS else df


def correlation_matrix(df: pd.DataFrame, cols: list[str], method: str = "spearman") -> pd.DataFrame | None:
    if len(cols) < 2:
        return None
    return df[cols].astype(float).corr(method=method, min_periods=5)


def numeric_pairs(df: pd.DataFrame, cols: list[str], method: str = "spearman", min_abs: float = 0.3) -> list[dict]:
    data = _sample(df)
    out = []
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            pair = data[[a, b]].dropna().astype(float)
            if len(pair) < 5 or pair[a].nunique() < 2 or pair[b].nunique() < 2:
                continue
            test = stats.spearmanr if method == "spearman" else stats.pearsonr
            r, p = test(pair[a], pair[b])
            if np.isnan(r) or abs(r) < min_abs:
                continue
            out.append(
                {
                    "type": "num-num",
                    "a": a,
                    "b": b,
                    "r": float(r),
                    "p": float(p),
                    "n": len(pair),
                    "strength": strength_word(r),
                    "effect": abs(float(r)),
                }
            )
    return sorted(out, key=lambda d: -d["effect"])


def num_cat_test(data: pd.DataFrame, num: str, cat: str) -> dict | None:
    """Kruskal-Wallis test of a number across groups."""
    sub = data[[num, cat]].dropna()
    groups = [g[num].astype(float).values for _, g in sub.groupby(cat, observed=True) if len(g) >= 2]
    k, n = len(groups), len(sub)
    if k < 2 or n - k <= 0:
        return None
    try:
        h, p = stats.kruskal(*groups)
    except ValueError:
        return None
    eps2 = max(0.0, (h - k + 1) / (n - k))  # epsilon squared
    medians = sub.groupby(cat, observed=True)[num].median().sort_values(ascending=False)
    return {
        "type": "num-cat",
        "a": num,
        "b": cat,
        "h": float(h),
        "p": float(p),
        "n": n,
        "effect": eps2,
        "strength": "strong"
        if eps2 >= 0.26
        else "moderate"
        if eps2 >= 0.08
        else "weak"
        if eps2 >= 0.02
        else "very weak / none",
        "highest": (medians.index[0], float(medians.iloc[0])),
        "lowest": (medians.index[-1], float(medians.iloc[-1])),
    }


def cat_cat_test(data: pd.DataFrame, a: str, b: str) -> dict | None:
    """Chi-square test with Cramer's V."""
    table = pd.crosstab(data[a].astype(str), data[b].astype(str))
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    chi2, p, dof, expected = stats.chi2_contingency(table)
    n = table.values.sum()
    v = float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))
    return {
        "type": "cat-cat",
        "a": a,
        "b": b,
        "chi2": float(chi2),
        "p": float(p),
        "n": int(n),
        "effect": v,
        "strength": strength_word(v),
        "small_expected": bool((expected < 5).mean() > 0.2),
        "table": table,
    }


def time_trend(df: pd.DataFrame, date_col: str, value_col: str, how: str = "mean") -> dict | None:
    sub = df[[date_col, value_col]].dropna().sort_values(date_col)
    if len(sub) < 3:
        return None
    span = sub[date_col].max() - sub[date_col].min()
    period = pick_period(span)
    grouped = sub.groupby(sub[date_col].dt.to_period(period))[value_col].agg(how)
    grouped.index = grouped.index.to_timestamp()
    if len(grouped) < 3:
        return None
    rho, p = stats.spearmanr(np.arange(len(grouped)), grouped.values)
    first, last = grouped.iloc[0], grouped.iloc[-1]
    change = pct(last - first, abs(first)) if first else np.nan
    if p < 0.05 and abs(rho) >= 0.3:
        word = "an **upward**" if rho > 0 else "a **downward**"
        insight = f"Over time, **{value_col}** shows {word} trend"
    else:
        insight = f"**{value_col}** shows **no clear trend** over time"
    if not np.isnan(change):
        insight += f" (first period → last period: {change:+.0f}%)."
    else:
        insight += "."
    return {"series": grouped, "period": period, "rho": float(rho), "p": float(p), "insight": insight}
