"""Find, rate and rank patterns in a dataset."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from . import analysis as an
from .analysis import nice, short
from .types import ColumnProfile, columns_of, name_tokens

MAX_COLS = 20
MIN_GROUP = 5
OUTCOME_WORDS = {
    "cgpa",
    "gpa",
    "score",
    "grade",
    "mark",
    "marks",
    "result",
    "total",
    "sales",
    "revenue",
    "profit",
    "income",
    "salary",
    "price",
    "rating",
    "performance",
    "satisfaction",
    "cost",
    "amount",
    "tip",
    "survived",
    "churn",
    "churned",
    "default",
    "defaulted",
    "passed",
    "fraud",
    "attrition",
    "success",
    "target",
    "outcome",
    "yield",
    "mpg",
    "value",
    "pay",
    "wage",
    "spend",
    "spending",
    "conversion",
    "returned",
    "delay",
}
ADDITIVE_WORDS = {"total", "amount", "sales", "revenue", "profit", "quantity", "qty", "cost", "paid", "spend", "units"}
NOT_ADDITIVE = {"price", "rate", "average", "avg", "mean", "score", "per", "age"}


@dataclass
class Trust:
    level: str
    reason: str


@dataclass
class Finding:
    id: str
    kind: str
    text: str
    columns: list[str]
    trust: Trust
    effect: float
    p: float | None = None
    traps: list[str] = field(default_factory=list)
    chart: dict = field(default_factory=dict)
    technical: str = ""
    score: float = 0.0
    headline: str = ""
    use: str = ""
    table: pd.DataFrame | None = None


def as_groups(df: pd.DataFrame, profiles: dict[str, ColumnProfile]) -> pd.DataFrame:
    """Copy with booleans as Yes/No labels."""
    out = df.copy()
    for c in columns_of(profiles, "boolean"):
        out[c] = df[c].map({True: "Yes", False: "No"}).astype("object")
    return out


def merge_label_spellings(df: pd.DataFrame, profiles: dict[str, ColumnProfile]) -> pd.DataFrame:
    out = df.copy()
    for c in columns_of(profiles, "categorical"):
        counts = df[c].dropna().astype(str).value_counts()
        mapping = {}
        for group in an.inconsistent_labels(df[c]):
            best = max(group, key=lambda v: counts[v])
            mapping.update({v: best for v in group})
        if mapping:
            out[c] = df[c].map(lambda v: mapping.get(str(v), v) if pd.notna(v) else v)
    return out


def is_outcome(col: str) -> bool:
    return bool(set(name_tokens(col)) & OUTCOME_WORDS)


def is_additive(col: str) -> bool:
    t = set(name_tokens(col))
    return bool(t & ADDITIVE_WORDS) and not t & NOT_ADDITIVE


def judge(p: float, n: int, smallest_group: int | None = None) -> Trust:
    """Rate evidence from the p-value and sample size."""
    size = f"{n:,} rows"
    if p >= 0.05:
        return Trust("weak", f"A pattern this small could easily be luck ({size}).")
    if n < 30 or (smallest_group is not None and smallest_group < 10):
        few = (
            f"one group has only {smallest_group} rows"
            if smallest_group is not None and smallest_group < 10
            else f"there are only {n} rows"
        )
        return Trust("weak", f"It passes the test for luck, but {few}.")
    if p < 0.01 and n >= 80:
        return Trust("strong", f"Very unlikely to be luck, and it is based on {size}.")
    return Trust("moderate", f"Probably not luck, but more data would make it surer ({size}).")


def false_discovery(ps: list[float]) -> np.ndarray:
    return stats.false_discovery_control(np.clip(ps, 0, 1)) if len(ps) else np.array([])


def extreme_value(s: pd.Series) -> tuple[float, float] | None:
    x = s.dropna().astype(float)
    if len(x) < 20:
        return None
    top, second = x.nlargest(2)
    q1, q3 = x.quantile([0.25, 0.75])
    if second > 0 and top >= 3 * second and top > q3 + 3 * (q3 - q1):
        return float(top), float(second)
    return None


def calculated_pairs(df: pd.DataFrame, nums: list[str]) -> dict[frozenset, str]:
    """Detect columns that are sums or products of others."""
    out: dict[frozenset, str] = {}
    data = df[nums[:12]].dropna().astype(float).head(2000)
    if len(data) < 10:
        return out
    for t in data:
        others = [c for c in data if c != t]
        for i, x in enumerate(others):
            for y in others[i + 1 :]:
                for sym, made in (("×", data[x] * data[y]), ("+", data[x] + data[y])):
                    close = (data[t] - made).abs() <= 0.005 * data[t].abs().clip(lower=1e-9)
                    if close.mean() > 0.95:
                        for part in (x, y):
                            out[frozenset((t, part))] = (
                                f"**{nice(t)}** is calculated as {nice(x)} {sym} {nice(y)}, so this link is arithmetic, not a discovery."
                            )
    return out


def _rank_r(a, b) -> float:
    if len(a) < 5 or pd.Series(a).nunique() < 2 or pd.Series(b).nunique() < 2:
        return np.nan
    return float(stats.spearmanr(a, b)[0])


def hidden_cause_numeric(gdf, a, b, r, nums, cats, calculated) -> tuple[str | None, bool]:
    """Check whether a link survives controlling for a third column."""
    shrunk = None
    for c in cats:
        d = gdf[[a, b, c]].dropna()
        rs, ws = [], []
        for _, g in d.groupby(c):
            if len(g) >= 15:
                v = _rank_r(g[a], g[b])
                if not np.isnan(v):
                    rs.append(v), ws.append(len(g))
        if len(rs) < 2 or sum(ws) < 0.7 * len(d):
            continue
        inside = float(np.average(rs, weights=ws))
        if inside * r < 0 and abs(inside) >= 0.15:
            return f"This pattern **reverses** inside each **{nice(c)}** group. The overall figure hides that.", True
        if abs(inside) < 0.5 * abs(r):
            shrunk = (
                shrunk
                or f"Most of this link disappears inside each **{nice(c)}** group, so **{nice(c)}** may be the real explanation."
            )
    for z in nums:
        if z in (a, b) or frozenset((a, z)) in calculated or frozenset((b, z)) in calculated:
            continue
        d = gdf[[a, b, z]].dropna().astype(float)
        if len(d) < 30:
            continue
        rab, raz, rbz = _rank_r(d[a], d[b]), _rank_r(d[a], d[z]), _rank_r(d[b], d[z])
        den = np.sqrt(max((1 - raz**2) * (1 - rbz**2), 1e-9))
        if abs((rab - raz * rbz) / den) < 0.5 * abs(rab):
            shrunk = (
                shrunk
                or f"Most of this link disappears when **{nice(z)}** is held constant, so **{nice(z)}** may be the real explanation."
            )
    return shrunk, False


def hidden_cause_groups(gdf, num, cat, hi, lo, cats) -> tuple[str | None, bool]:
    base = gdf.groupby(cat)[num].median()
    gap = base[hi] - base[lo]
    if not gap:
        return None, False
    for c in cats:
        if c == cat:
            continue
        d = gdf[gdf[cat].isin([hi, lo])][[num, cat, c]].dropna()
        gaps, ws = [], []
        for _, g in d.groupby(c):
            x, y = g.loc[g[cat] == hi, num], g.loc[g[cat] == lo, num]
            if len(x) >= 8 and len(y) >= 8:
                gaps.append(float(x.median() - y.median())), ws.append(len(g))
        if len(gaps) < 2 or sum(ws) < 0.7 * len(d):
            continue
        inside = float(np.average(gaps, weights=ws))
        if inside < -0.25 * gap:
            return f"This difference **reverses** inside each **{nice(c)}** group. The overall figure hides that.", True
        if inside < 0.5 * gap:
            return (
                f"Most of this difference disappears inside each **{nice(c)}** group, so **{nice(c)}** may be the real explanation.",
                False,
            )
    return None, False


def compare(
    gdf: pd.DataFrame,
    profiles: dict[str, ColumnProfile],
    a: str,
    b: str,
    method: str = "spearman",
    context: dict | None = None,
) -> Finding | None:
    ctx = context or {"nums": [], "cats": [], "calculated": {}}
    ka, kb = profiles[a].kind, profiles[b].kind
    grp = ("categorical", "boolean")
    if "datetime" in (ka, kb):
        date, val = (a, b) if ka == "datetime" else (b, a)
        return trend(gdf, profiles, date, val) if profiles[val].kind == "numeric" else None
    if ka == kb == "numeric":
        return _num_num(gdf, profiles, a, b, method, ctx)
    if ka in grp and kb in grp:
        return _cat_cat(gdf, a, b, ctx)
    if {ka, kb} <= {"numeric", *grp}:
        num, cat = (a, b) if ka == "numeric" else (b, a)
        return _num_cat(gdf, profiles, num, cat, ctx)
    return None


def _num_num(gdf, profiles, a, b, method, ctx) -> Finding | None:
    if is_outcome(a) and not is_outcome(b):
        a, b = b, a
    pair = an.numeric_pairs(gdf, [a, b], method, min_abs=0)
    if not pair:
        return None
    res, d = pair[0], gdf[[a, b]].dropna().astype(float)
    r = res["r"]
    f = lambda v: an.fmt_num(v, profiles[b])
    lo_cut, hi_cut = d[a].quantile([1 / 3, 2 / 3])
    low, high = d.loc[d[a] <= lo_cut, b].median(), d.loc[d[a] >= hi_cut, b].median()
    if res["p"] >= 0.05 or abs(r) < 0.1:
        text = f"There is no reliable link between **{nice(a)}** and **{nice(b)}**."
    elif lo_cut < hi_cut and (high - low) * r > 0:
        text = (
            f"When **{nice(a)}** is high (top third of rows), the typical **{nice(b)}** is **{f(high)}**. "
            f"When it is low (bottom third), it is **{f(low)}**."
        )
    else:
        text = f"**{nice(b)}** tends to {'rise' if r > 0 else 'fall'} as **{nice(a)}** rises."
    out = Finding(
        f"link:{a}|{b}",
        "link",
        text,
        [a, b],
        judge(res["p"], res["n"]),
        abs(r),
        res["p"],
        chart={"type": "scatter", "x": a, "y": b},
        technical=f"{method.capitalize()} correlation = {r:.2f}, p = {res['p']:.2g}, n = {res['n']:,}",
    )
    if res["p"] < 0.05 and abs(r) >= 0.1:
        out.headline = f"{short(b)} {'rises' if r > 0 else 'falls'} as {short(a)} rises"
        out.use = f"Look at {nice(a)} early when you try to explain {nice(b)}."
        out.text += turning_point(d, a, b, r, profiles)
    key = frozenset((a, b))
    if key in ctx["calculated"]:
        out.traps.append(ctx["calculated"][key])
    elif res["p"] < 0.05:
        warn, flipped = hidden_cause_numeric(gdf, a, b, r, ctx["nums"], ctx["cats"], ctx["calculated"])
        if warn:
            out.traps.append(warn)
            out.score = 0.3 if flipped else 0.0
    return out


def turning_point(d, a, b, r, profiles) -> str:
    """Find where a link changes most sharply."""
    if len(d) < 60 or d[a].nunique() < 10:
        return ""
    rank = d[b].rank().to_numpy()
    total, best = ((rank - rank.mean()) ** 2).sum(), (0.0, None)
    for q in np.arange(0.15, 0.86, 0.05):
        cut = float(d[a].quantile(q))
        hit = (d[a] > cut).to_numpy()
        if min(hit.sum(), (~hit).sum()) < 0.12 * len(d):
            continue
        between = sum(m.sum() * (rank[m].mean() - rank.mean()) ** 2 for m in (hit, ~hit)) / total
        if between > best[0]:
            best = (between, cut)
    if best[1] is None or best[0] < 1.1 * r * r:
        return ""
    up, down = d.loc[d[a] > best[1], b].median(), d.loc[d[a] <= best[1], b].median()
    if (up - down) * r <= 0:
        return ""
    f = lambda v, c: an.fmt_num(v, profiles[c])
    return (
        f" The change is sharpest around {nice(a)} **{f(best[1], a)}**: the typical value is **{f(down, b)}** up to that point "
        f"and **{f(up, b)}** above it."
    )


def too_close(d: pd.DataFrame, num: str, cat: str, first, second) -> str | None:
    x, y = (d.loc[d[cat].astype(str) == str(g), num].astype(float) for g in (first, second))
    if min(len(x), len(y)) < 3 or stats.mannwhitneyu(x, y).pvalue < 0.05:
        return None
    return f"**{first}** and **{second}** are too close to call, so treat them as joint highest."


def _num_cat(gdf, profiles, num, cat, ctx) -> Finding | None:
    d = gdf[[num, cat]].dropna()
    sizes = d[cat].astype(str).value_counts()
    keep = sizes[sizes >= MIN_GROUP].index
    d = d[d[cat].astype(str).isin(keep)]
    res = an.num_cat_test(an._sample(d), num, cat) if len(keep) >= 2 else None
    if not res:
        return None
    (hi, hv), (lo, lv) = res["highest"], res["lowest"]
    f = lambda v: an.fmt_num(v, profiles[num])
    if res["p"] >= 0.05:
        text = f"**{nice(num)}** does not reliably differ between **{nice(cat)}** groups."
    elif hv == lv:
        text = (
            f"**{nice(num)}** differs between **{nice(cat)}** groups, although the typical value is the same ({f(hv)})."
        )
    else:
        text = (
            f"The typical **{nice(num)}** is highest where **{nice(cat)}** is **{hi}** (**{f(hv)}**) "
            f"and lowest where it is **{lo}** (**{f(lv)}**)."
        )
    out = Finding(
        f"link:{num}|{cat}",
        "link",
        text,
        [num, cat],
        judge(res["p"], res["n"], int(sizes[keep].min())),
        float(np.sqrt(res["effect"])),
        res["p"],
        chart={"type": "box", "num": num, "cat": cat},
        technical=f"Kruskal-Wallis H = {res['h']:.2f}, p = {res['p']:.2g}, ε² = {res['effect']:.2f}, n = {res['n']:,}",
    )
    if res["p"] < 0.05:
        yes_no = profiles[cat].kind == "boolean"
        if len(keep) > 2:
            top = d.groupby(d[cat].astype(str))[num].median().sort_values(ascending=False).index
            close = too_close(d, num, cat, top[0], top[1])
            out.traps += [close] if close else []
        out.headline = (
            f"{short(num)} is higher when {short(cat)} is {hi}" if yes_no else f"{short(num)} is highest for {hi}"
        )
        out.use = f"Compare {nice(num)} within each {nice(cat)} group. The overall average hides the gap."
        if yes_no and cat != ctx.get("goal"):
            out.traps.append(f"The link may run the other way: **{nice(num)}** could be what decides **{nice(cat)}**.")
        warn, flipped = hidden_cause_groups(
            d.join(gdf[[c for c in ctx["cats"] if c != cat]]), num, cat, hi, lo, ctx["cats"]
        )
        if warn:
            out.traps.append(warn)
            out.score = 0.3 if flipped else 0.0
    return out


def _cat_cat(gdf, a, b, ctx) -> Finding | None:
    if is_outcome(a) and not is_outcome(b):
        a, b = b, a
    d = gdf[[a, b]].dropna().astype(str)
    for c in (a, b):
        vc = d[c].value_counts()
        d = d[d[c].isin(vc[vc >= MIN_GROUP].index)]
    if d.empty or d[a].nunique() > 20 or d[b].nunique() > 20:
        return None
    res = an.cat_cat_test(an._sample(d), a, b)
    if not res:
        return None
    share = res["table"].div(res["table"].sum(axis=1), axis=0) * 100
    val = "Yes" if set(share.columns) == {"Yes", "No"} else (share.max() - share.min()).idxmax()
    hi, lo = share[val].idxmax(), share[val].idxmin()
    if res["p"] >= 0.05:
        text = f"There is no reliable link between **{nice(a)}** and **{nice(b)}**."
    else:
        text = (
            f"**{nice(b)}** is **{nice(val)}** for **{share.loc[hi, val]:.0f}%** of rows where **{nice(a)}** is **{hi}**, "
            f"but only **{share.loc[lo, val]:.0f}%** where it is **{lo}**."
        )
    out = Finding(
        f"link:{a}|{b}",
        "link",
        text,
        [a, b],
        judge(res["p"], res["n"], int(res["table"].sum(axis=1).min())),
        res["effect"],
        res["p"],
        chart={"type": "crosstab", "a": a, "b": b},
        technical=f"Chi-square = {res['chi2']:.2f}, p = {res['p']:.2g}, Cramér's V = {res['effect']:.2f}, n = {res['n']:,}",
    )
    if res["p"] < 0.05:
        out.headline = (
            f"{short(b)} is most common when {short(a)} is {hi}"
            if val == "Yes"
            else f"{short(b)} differs by {short(a)}"
        )
        out.use = (
            f"Start with {nice(a)} when you try to explain {nice(b)}."
            if b == ctx.get("goal")
            else f"Look at {nice(b)} separately for each {nice(a)} group."
        )
    if res["small_expected"]:
        out.traps.append("Some combinations have very few rows, so the test is less reliable.")
    return out


def trend(gdf, profiles, date, val) -> Finding | None:
    d = gdf[[date, val]].dropna().sort_values(date)
    if len(d) < 12 or d[date].nunique() < 6 or d[val].nunique() < 2:
        return None
    rho, p = stats.spearmanr(d[date].astype("int64"), d[val].astype(float))
    start, end = d[date].min(), d[date].max()
    third = (end - start) / 3
    first, last = d.loc[d[date] <= start + third, val].median(), d.loc[d[date] >= end - third, val].median()
    f = lambda v: an.fmt_num(v, profiles[val])
    if p >= 0.05 or pd.isna(first) or pd.isna(last):
        text = f"**{nice(val)}** shows no reliable rise or fall over time."
    else:
        change = f", a change of **{an.pct(last - first, abs(first)):+.0f}%**" if first else ""
        text = (
            f"The typical **{nice(val)}** went from **{f(first)}** in the first third of the period "
            f"to **{f(last)}** in the last third{change}."
        )
    head = "" if p >= 0.05 else f"{short(val)} has gone {'up' if rho > 0 else 'down'} over time"
    return Finding(
        f"trend:{date}|{val}",
        "trend",
        text,
        [val, date],
        judge(p, len(d)),
        abs(float(rho)),
        float(p),
        headline=head,
        use=f"Find out what changed during the period, and whether {short(val)} is still moving.",
        chart={"type": "trend", "date": date, "value": val, "how": "median"},
        technical=f"Spearman correlation with date = {rho:.2f}, p = {p:.2g}, n = {len(d):,}",
    )


def share_gap(gdf, profiles, num, cat) -> Finding | None:
    """Compare a group's share of rows with its share of the total."""
    d = gdf[[num, cat]].dropna()
    ext = extreme_value(d[num])
    note = ""
    if ext:
        d = d[d[num] < ext[0]]
        note = f" This leaves out the one extreme value of {an.fmt_num(ext[0], profiles[num])}."
    labels = d[cat].astype(str)
    if len(d) < 50 or (d[num] < 0).any() or d[num].sum() <= 0 or not 2 <= labels.nunique() <= 12:
        return None
    rows = labels.value_counts(normalize=True) * 100
    value = d.groupby(labels)[num].sum() / d[num].sum() * 100
    gap = (value - rows).dropna()
    g = gap.abs().idxmax()
    if abs(gap[g]) < 10:
        return None
    rng, hit, x = np.random.default_rng(0), (labels == g).to_numpy(), d[num].to_numpy(float)
    m = min(len(x), 5000)
    reps = []
    for _ in range(300):
        i = rng.integers(0, len(x), m)
        reps.append(x[i][hit[i]].sum() / x[i].sum() * 100 - hit[i].mean() * 100)
    low, high = np.percentile(reps, [2.5, 97.5])
    sure = low * high > 0
    trust = (
        Trust(
            "strong" if len(d) >= 100 else "moderate",
            f"The gap stays when the {len(d):,} rows are resampled 300 times.",
        )
        if sure
        else Trust(
            "weak", "The gap comes and goes when the rows are resampled, so a few large values may be driving it."
        )
    )
    word = "but" if gap[g] > 0 else "but only"
    return Finding(
        f"share:{num}|{cat}",
        "share",
        f"**{g}** is **{rows[g]:.0f}%** of rows {word} **{value[g]:.0f}%** of all **{nice(num)}**.{note}",
        [num, cat],
        trust,
        min(1.0, abs(gap[g]) / 40),
        None,
        headline=(
            f"{g} brings in more {short(num)} than its size suggests"
            if gap[g] > 0
            else f"{g} is common but adds little {short(num)}"
        ),
        use="Judge groups by what they contribute, not only by how often they appear.",
        chart={"type": "share", "num": num, "cat": cat},
        technical=f"Gap = {gap[g]:+.0f} points, bootstrap 95% interval {low:.0f} to {high:.0f}, n = {len(d):,}",
    )


def extreme_finding(df, profiles, col) -> Finding | None:
    ext = extreme_value(df[col])
    if not ext:
        return None
    x = df[col].dropna().astype(float)
    rest = x[x < ext[0]]
    moved = abs(x.mean() - rest.mean()) / abs(rest.mean()) if rest.mean() else 1.0
    f = lambda v: an.fmt_num(v, profiles[col])
    return Finding(
        f"extreme:{col}",
        "extreme",
        f"One **{nice(col)}** of **{f(ext[0])}** is about **{ext[0] / ext[1]:.0f} times** the next largest ({f(ext[1])}). "
        + (
            f"It alone moves the average from **{f(rest.mean())}** to **{f(x.mean())}**."
            if moved >= 0.01
            else "The average barely changes, but it stretches the range."
        ),
        [col],
        Trust("strong", "Read directly from your data, not estimated."),
        0.9 if moved >= 0.05 else 0.35,
        headline=f"One {short(col)} is far bigger than the rest",
        use="Find this record and confirm it before you share any averages.",
        traps=["It could be a typing mistake or a real, unusual case. Check the original record before removing it."],
        chart={"type": "strip", "col": col},
        technical=f"Mean with it = {f(x.mean())}, without it = {f(rest.mean())}, n = {len(x):,}",
    )


def same_information(gdf, cols: list[str]) -> dict[str, str]:
    """Map duplicate columns to the one they repeat."""
    out: dict[str, str] = {}
    small = [c for c in cols if 2 <= gdf[c].nunique() <= 20]
    for i, a in enumerate(small):
        for b in small[i + 1 :]:
            if a in out or b in out:
                continue
            t = pd.crosstab(gdf[a], gdf[b])
            n = t.values.sum()
            if n >= 20 and t.shape[0] == t.shape[1] and min(t.max(axis=0).sum(), t.max(axis=1).sum()) / n > 0.99:
                out[b] = a
    return out


def context_for(gdf, profiles) -> dict:
    nums = columns_of(profiles, "numeric")[:MAX_COLS]
    cats = [c for c in columns_of(profiles, "categorical", "boolean") if 2 <= gdf[c].nunique() <= 20][:MAX_COLS]
    return {
        "nums": nums,
        "cats": cats,
        "dates": columns_of(profiles, "datetime")[:2],
        "calculated": calculated_pairs(gdf, nums),
    }


def in_words_of(f: Finding, noun: str) -> Finding:
    if noun != "rows":
        swap = lambda t: t.replace(" rows", f" {noun}")
        f.text, f.use, f.traps, f.headline = swap(f.text), swap(f.use), [swap(t) for t in f.traps], swap(f.headline)
        f.trust = Trust(f.trust.level, swap(f.trust.reason))
    return f


def find_insights(
    df: pd.DataFrame, profiles: dict[str, ColumnProfile], method: str = "spearman", noun: str = "rows"
) -> list[Finding]:
    """Return all findings, ranked."""
    from . import discover as dis
    from .about import main_outcome

    gdf = an._sample(as_groups(df, profiles))
    ctx = context_for(gdf, profiles)
    repeats = same_information(gdf, ctx["cats"] + ctx["nums"])
    for k in ("nums", "cats"):
        ctx[k] = [c for c in ctx[k] if c not in repeats]
    goal = ctx["goal"] = main_outcome(profiles)
    cols = ctx["nums"] + ctx["cats"]
    tested = [compare(gdf, profiles, a, b, method, ctx) for i, a in enumerate(cols) for b in cols[i + 1 :]]
    tested += [trend(gdf, profiles, d, v) for d in ctx["dates"] for v in ctx["nums"]]
    tested += (
        dis.curves(gdf, profiles, ctx) + dis.busy_times(gdf, profiles, ctx) + dis.telling_words(gdf, profiles, ctx)
    )
    tested = [f for f in tested if f]

    kept = []
    for f, q in zip(tested, false_discovery([f.p for f in tested])):
        if q >= 0.05 or f.effect < 0.15 or any("arithmetic" in t for t in f.traps):
            continue
        if f.trust.level == "strong" and q >= 0.01:
            f.trust = Trust("moderate", "Probably not luck, but many pairs were checked, so treat it with some care.")
        kept.append(f)
    groups = dis.natural_groups(gdf, profiles, ctx, noun)
    kept += [groups] if groups else []
    kept += [x for v in ctx["nums"] if is_additive(v) for c in ctx["cats"] if (x := share_gap(gdf, profiles, v, c))]
    kept += [x for v in ctx["nums"] if is_additive(v) and (x := dis.concentration(gdf, profiles, v))]
    kept += [x for v in ctx["nums"] if (x := extreme_finding(df, profiles, v))]
    kept += dis.surprising_silence(tested, gdf, profiles, ctx, groups)

    for f in kept:
        s = f.effect * {"strong": 1.0, "moderate": 0.8, "weak": 0.4}[f.trust.level] + f.score
        if goal in f.columns:
            s *= 1.8
        elif any(is_outcome(c) for c in f.columns):
            s *= 1.15
        if f.kind == "link" and f.effect > 0.85:
            s *= 0.4
        if any("other way" in t or "real explanation" in t for t in f.traps):
            s *= 0.6
        f.score = s
    # near-duplicate columns count as covered together
    alike = [set(f.columns) for f in tested if f.kind == "link" and f.effect > 0.8]
    # greedy pick, penalising columns already covered
    ranked, seen = [], {}
    repeat = lambda f: any(
        c != goal and any(c in pair and any(o in seen for o in pair - {c}) for pair in alike) for c in f.columns
    )
    worth = lambda f: (
        (0.45 if repeat(f) else 1)
        * f.score
        * 0.75 ** sum(seen.get(k, 0) for k in f.columns if k != goal)
        * 0.85 ** seen.get("kind " + f.kind, 0)
    )
    while kept:
        best = max(kept, key=worth)
        kept.remove(best)
        ranked.append(in_words_of(best, noun))
        for k in [*best.columns, "kind " + best.kind]:
            seen[k] = seen.get(k, 0) + 1
    return ranked
