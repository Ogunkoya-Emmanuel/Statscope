"""Clusters, curved links, busy days, telling words and missing links."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist

from . import analysis as an
from .analysis import nice, short
from .insights import Finding, Trust, extreme_value, is_outcome, judge
from .types import columns_of

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _kmeans(x: np.ndarray, k: int, rng, tries: int = 6) -> tuple[np.ndarray, np.ndarray]:
    best = (np.inf, None, None)
    for _ in range(tries):
        c = x[[rng.integers(len(x))]]
        while len(c) < k:
            d = cdist(x, c).min(axis=1) ** 2
            c = np.vstack([c, x[rng.choice(len(x), p=d / d.sum())]])
        for _ in range(40):
            lab = cdist(x, c).argmin(axis=1)
            new = np.array([x[lab == j].mean(axis=0) if (lab == j).any() else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        cost = (cdist(x, c).min(axis=1) ** 2).sum()
        if cost < best[0]:
            best = (cost, lab, c)
    return best[1], best[2]


def _separation(dist: np.ndarray, lab: np.ndarray) -> float:
    """Mean silhouette score."""
    ks = np.unique(lab)
    means = np.stack([dist[:, lab == k].sum(axis=1) for k in ks], axis=1)
    sizes = np.array([(lab == k).sum() for k in ks])
    own = np.searchsorted(ks, lab)
    i = np.arange(len(lab))
    a = means[i, own] / np.maximum(sizes[own] - 1, 1)
    other = means / sizes
    other[i, own] = np.inf
    b = other.min(axis=1)
    return float(np.mean((b - a) / np.maximum(np.maximum(a, b), 1e-12)))


def _best_split(x: np.ndarray, rng, tries: int = 6):
    dist, best = cdist(x, x), (-1.0, 0, None)
    for k in range(2, 8):
        lab, c = _kmeans(x, k, rng, tries)
        if np.bincount(lab, minlength=k).min() < 0.05 * len(x):
            continue
        s = _separation(dist, lab)
        if s > best[0]:
            best = (s, k, c)
    return best


def _level(value: float, s: pd.Series) -> str:
    share = float((s < value).mean())
    return "low" if share < 0.3 else "high" if share > 0.7 else "medium"


def natural_groups(gdf, profiles, ctx, noun: str = "rows") -> Finding | None:
    """k-means on pairs of columns, kept only if clearer than random data."""

    def usable(c):
        s = gdf[c].dropna()
        return s.nunique() >= 12 and s.value_counts(normalize=True).iloc[0] < 0.2

    nums = sorted([c for c in ctx["nums"] if usable(c)], key=lambda c: not is_outcome(c))[:6]
    rng, found = np.random.default_rng(0), []
    for i, a in enumerate(nums):
        for b in nums[i + 1 :]:
            if frozenset((a, b)) in ctx["calculated"]:
                continue
            d = gdf[[a, b]].dropna().astype(float)
            if len(d) < 60:
                continue
            t = d.copy()
            for c in (a, b):  # reduce skew before scaling
                if abs(t[c].skew()) > 1 and t[c].min() >= 0:
                    t[c] = np.log1p(t[c])
            mu, sd = t.mean(), t.std()
            z = (t - mu) / sd
            x = z.sample(min(len(z), 500), random_state=0).to_numpy()
            r = float(np.corrcoef(x.T)[0, 1])
            if abs(r) > 0.98:
                continue
            s, k, c = _best_split(x, rng)
            if k and s >= 0.48:
                found.append((s, k, c, a, b, d, z, r, len(x)))
    for s, k, centres, a, b, d, z, r, m in sorted(found, key=lambda f: -f[0])[:3]:
        chol = np.linalg.cholesky([[1, r], [r, 1]])
        # baseline: best score on random data with the same correlation
        random = [_best_split(rng.standard_normal((m, 2)) @ chol.T, rng, 3)[0] for _ in range(12)]
        if s < max(random) + 0.05:
            continue
        lab = cdist(z.to_numpy(), centres).argmin(axis=1)
        return _describe_groups(gdf, profiles, ctx, noun, a, b, d, lab, k, s, max(random))
    return None


def _describe_groups(gdf, profiles, ctx, noun, a, b, d, lab, k, s, random) -> Finding:
    f = lambda v, c: an.fmt_num(float(v), profiles[c])
    rows, names = [], {}
    med = d.groupby(lab).median()
    level = (
        (lambda j, c: "higher" if med.loc[j, c] > med.loc[1 - j, c] else "lower")
        if k == 2
        else (lambda j, c: _level(med.loc[j, c], d[c]))
    )
    base = [f"{level(j, a).capitalize()} {short(a)}, {level(j, b)} {short(b)}" for j in range(k)]
    for j in range(k):
        names[j] = base[j] if base.count(base[j]) == 1 else f"{base[j]} ({f(med.loc[j, a], a)}, {f(med.loc[j, b], b)})"
    for j in range(k):
        idx = d.index[lab == j]
        extra = []
        for c in ctx["nums"]:
            if c in (a, b):
                continue
            whole, part = gdf[c].dropna().astype(float), gdf.loc[idx, c].dropna().astype(float)
            if len(part) >= 5 and whole.std() > 0 and abs(part.median() - whole.median()) > 0.6 * whole.std():
                extra.append(
                    f"{'higher' if part.median() > whole.median() else 'lower'} {nice(c)} ({f(part.median(), c)})"
                )
        for c in ctx["cats"]:
            whole, part = gdf[c].dropna().astype(str).value_counts(normalize=True), gdf.loc[idx, c].dropna().astype(str)
            if len(part) >= 10:
                share = part.value_counts(normalize=True)
                gap = (share - whole.reindex(share.index)).max()
                if gap > 0.2:
                    v = (share - whole.reindex(share.index)).idxmax()
                    extra.append(f"mostly {v}" if share[v] > 0.6 else f"more {v}")
        rows.append(
            {
                "Group": names[j],
                "Share": f"{100 * (lab == j).mean():.0f}%",
                "n": int((lab == j).sum()),
                f"Typical {nice(a)}": f(med.loc[j, a], a),
                f"Typical {nice(b)}": f(med.loc[j, b], b),
                "Also": ", ".join(extra[:3]) or "nothing else stands out",
            }
        )
    table = pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
    top, last = table.iloc[0], table.iloc[1]
    text = (
        f"Together, **{nice(a)}** and **{nice(b)}** split the {noun} into **{k}** groups. "
        f"The largest is **{top['Group']}** (**{top['Share']}** of rows), followed by **{last['Group']}** (**{last['Share']}**)."
    )
    who = noun.capitalize() if noun != "rows" else "The rows"
    return Finding(
        f"groups:{a}|{b}",
        "groups",
        text,
        [a, b],
        Trust(
            "strong" if s > random + 0.12 else "moderate",
            "The groups are clearer than in random data of the same size, though their exact edges are a judgement call.",
        ),
        0.95 if abs(d[a].corr(d[b], method="spearman")) < 0.5 else 0.5,
        headline=f"{who} fall into {k} distinct groups",
        use="Plan for each group separately. One overall average describes none of them well.",
        chart={
            "type": "clusters",
            "x": a,
            "y": b,
            "names": pd.Series([names[j] for j in lab], index=d.index),
            "order": table["Group"].tolist(),
        },
        technical=f"k-means, k = {k}, silhouette = {s:.2f} (best of 12 random datasets = {random:.2f}), n = {len(d):,}",
        table=table.drop(columns="n"),
    )


def curves(gdf, profiles, ctx) -> list[Finding]:
    """Peaks and dips that rank correlation misses."""
    out = []
    for a in ctx["nums"]:
        for b in ctx["nums"]:
            if a == b or (is_outcome(a) and not is_outcome(b)) or frozenset((a, b)) in ctx["calculated"]:
                continue
            d = gdf[[a, b]].dropna().astype(float)
            if len(d) < 100 or d[a].nunique() < 10 or d[b].nunique() < 5 or abs(stats.spearmanr(d[a], d[b])[0]) > 0.25:
                continue
            bins = pd.qcut(d[a], 5, duplicates="drop")
            groups = [g[b].to_numpy() for _, g in d.groupby(bins, observed=True)]
            if len(groups) < 4 or min(map(len, groups)) < 12:
                continue
            h, p = stats.kruskal(*groups)
            mid = d.groupby(bins, observed=True)[b].median()
            inside = [j for j in (int(mid.to_numpy().argmax()), int(mid.to_numpy().argmin())) if 0 < j < len(mid) - 1]
            inside = [
                j
                for j in inside
                if (mid.iloc[j] - mid.iloc[0]) * (mid.iloc[j] - mid.iloc[-1]) > 0
                and max(stats.mannwhitneyu(groups[j], groups[e]).pvalue for e in (0, -1)) < 0.05
            ]
            if not inside:
                continue
            j = max(inside, key=lambda j: abs(mid.iloc[j] - d[b].median()))
            peak = mid.iloc[j] > mid.iloc[0]
            fa, fb = (lambda v: an.fmt_num(float(v), profiles[a])), (lambda v: an.fmt_num(float(v), profiles[b]))
            low, high = d.groupby(bins, observed=True)[a].min(), d.groupby(bins, observed=True)[a].max()
            band = [f"{fa(x)} to {fa(y)}" for x, y in zip(low, high)]
            out.append(
                Finding(
                    f"curve:{a}|{b}",
                    "curve",
                    f"The typical **{nice(b)}** is {'highest' if peak else 'lowest'} (**{fb(mid.iloc[j])}**) where **{nice(a)}** is {band[j]}. "
                    f"It is **{fb(mid.iloc[0])}** for the lowest {nice(a)} ({band[0]}) and **{fb(mid.iloc[-1])}** for the highest ({band[-1]}).",
                    [a, b],
                    judge(float(p), len(d), min(map(len, groups))),
                    float(np.sqrt(max(0, (h - len(groups) + 1) / (len(d) - len(groups))))),
                    float(p),
                    headline=f"{short(b)} {'peaks' if peak else 'dips'} at {short(a)} {band[j]}",
                    use=f"Don't expect {nice(b)} to keep rising or falling with {nice(a)}.",
                    chart={
                        "type": "bars",
                        "labels": band,
                        "values": mid.tolist(),
                        "name": f"Typical {nice(b)}",
                        "hi": j,
                    },
                    technical=f"Kruskal-Wallis across 5 bands: H = {h:.2f}, p = {p:.2g}, n = {len(d):,}",
                )
            )
    return out


def busy_times(gdf, profiles, ctx) -> list[Finding]:
    out = []
    for date in ctx["dates"]:
        d = gdf[date].dropna()
        if len(d) < 100 or (d.max() - d.min()).days < 56:
            continue
        counts = d.dt.day_name().value_counts().reindex(DAYS, fill_value=0)
        if (counts > 0).sum() == 7:
            p = float(stats.chisquare(counts).pvalue)
            top, low = counts.idxmax(), counts.idxmin()
            ratio = counts[top] / max(counts[low], 1)
            if ratio >= 1.5:
                out.append(
                    Finding(
                        f"busy:{date}",
                        "busy",
                        f"**{top}** has **{counts[top]:,}** rows and **{low}** has only **{counts[low]:,}**.",
                        [date],
                        judge(p, len(d)),
                        min(1.0, (ratio - 1) / 2),
                        p,
                        headline=f"{top} is the busiest day",
                        use=f"Expect more on {top} than on {low}, and plan around it.",
                        chart={
                            "type": "bars",
                            "labels": DAYS,
                            "values": counts.tolist(),
                            "name": "Rows",
                            "hi": DAYS.index(top),
                        },
                        technical=f"Chi-square against equal days: p = {p:.2g}, n = {len(d):,}",
                    )
                )
        for v in ctx["nums"]:
            t = pd.DataFrame({"v": gdf[v], "day": gdf[date].dt.day_name()}).dropna()
            r = (
                an.num_cat_test(t, "v", "day")
                if t["day"].value_counts().min() >= 10 and t["day"].nunique() >= 5
                else None
            )
            if r and r["highest"][1] != r["lowest"][1]:
                f = lambda x: an.fmt_num(float(x), profiles[v])
                m = t.groupby("day")["v"].median().reindex([x for x in DAYS if x in set(t["day"])])
                out.append(
                    Finding(
                        f"day:{date}|{v}",
                        "busy",
                        f"The typical **{nice(v)}** is highest on **{r['highest'][0]}** (**{f(r['highest'][1])}**) "
                        f"and lowest on **{r['lowest'][0]}** (**{f(r['lowest'][1])}**).",
                        [v, date],
                        judge(r["p"], r["n"]),
                        float(np.sqrt(r["effect"])),
                        r["p"],
                        headline=f"{short(v)} changes with the day of the week",
                        use="Compare like with like: the same weekday, not one day with the next.",
                        chart={
                            "type": "bars",
                            "labels": m.index.tolist(),
                            "values": m.tolist(),
                            "name": f"Typical {nice(v)}",
                            "hi": int(m.to_numpy().argmax()),
                        },
                        technical=f"Kruskal-Wallis H = {r['h']:.2f}, p = {r['p']:.2g}, n = {r['n']:,}",
                    )
                )
    return out


def telling_words(gdf, profiles, ctx) -> list[Finding]:
    """Words linked to higher or lower values, Bonferroni adjusted."""
    out = []
    targets = sorted(ctx["nums"], key=lambda c: not is_outcome(c))[:4]
    for t in columns_of(profiles, "text")[:3]:
        words = gdf[t].dropna().astype(str).str.lower().map(lambda x: set(re.findall(r"[a-z']{4,}", x)) - an.STOPWORDS)
        if len(words) < 40:
            continue
        counts = pd.Series([w for ws in words for w in ws]).value_counts()
        vocab = counts[(counts >= 10) & (counts <= len(words) - 10)].index[:40]
        for v in targets:
            y = gdf.loc[words.index, v].astype(float)
            best = None
            for w in vocab:
                has = words.map(lambda ws: w in ws)
                x1, x0 = y[has].dropna(), y[~has].dropna()
                if min(len(x1), len(x0)) < 10 or y.nunique() < 2:
                    continue
                u, p = stats.mannwhitneyu(x1, x0)
                if best is None or p < best[1]:
                    best = (w, p, abs(2 * u / (len(x1) * len(x0)) - 1), x1, x0)
            if best is None or best[3].median() == best[4].median():
                continue
            w, p, eff, x1, x0 = best
            p = min(1.0, p * len(vocab))
            f = lambda n: an.fmt_num(float(n), profiles[v])
            out.append(
                Finding(
                    f"word:{t}|{v}",
                    "word",
                    f"Where **{nice(t)}** mentions **{w}**, the typical **{nice(v)}** is **{f(x1.median())}**. "
                    f"Everywhere else it is **{f(x0.median())}**.",
                    [t, v],
                    judge(p, len(x1) + len(x0), len(x1)),
                    float(eff),
                    float(p),
                    headline=f"\u201c{w}\u201d goes with {'higher' if x1.median() > x0.median() else 'lower'} {short(v)}",
                    use=f"Read the entries that mention \u201c{w}\u201d to see why.",
                    chart={
                        "type": "bars",
                        "labels": [f"Mentions {w}", "Doesn't"],
                        "values": [x1.median(), x0.median()],
                        "name": f"Typical {nice(v)}",
                        "hi": 0,
                    },
                    technical=f"Mann-Whitney p = {p:.2g} after allowing for {len(vocab)} words, n = {len(x1)} vs {len(x0)}",
                )
            )
    return out


def concentration(gdf, profiles, v) -> Finding | None:
    x = gdf[v].dropna().astype(float)
    ext = extreme_value(x)
    note = f" This leaves out the one extreme value of {an.fmt_num(ext[0], profiles[v])}." if ext else ""
    x = x[x < ext[0]] if ext else x
    if len(x) < 50 or x.min() < 0 or x.sum() <= 0:
        return None
    k = max(1, round(len(x) * 0.1))
    share = float(x.nlargest(k).sum() / x.sum() * 100)
    if share < 35:
        return None
    return Finding(
        f"top:{v}",
        "top",
        f"The largest **10%** of rows make up **{share:.0f}%** of all **{nice(v)}**.{note}",
        [v],
        Trust("strong", "Added up directly from your data, not estimated."),
        min(1.0, share / 80),
        headline=f"A few rows bring in most of the {short(v)}"
        if share > 50
        else f"A few rows bring in much of the {short(v)}",
        use="Look after these few first, because losing one matters more than losing many others.",
        chart={
            "type": "bars",
            "labels": ["Largest 10%", "Other 90%"],
            "values": [share, 100 - share],
            "name": f"% of all {nice(v)}",
            "hi": 0,
        },
        technical=f"n = {len(x):,}",
    )


def surprising_silence(tested, gdf, profiles, ctx, groups) -> list[Finding]:
    """Expected links that are not there."""
    curved = {frozenset(f.columns) for f in tested if f.kind == "curve" and f.p < 0.05}
    skip = curved | ({frozenset(groups.columns)} if groups else set())
    out = []
    for f in tested:
        if f.chart.get("type") != "scatter" or f.effect > 0.1 or frozenset(f.columns) in skip:
            continue
        a, b = f.columns
        n = len(gdf[[a, b]].dropna())
        if not is_outcome(b) or n < 100 or f.effect + 1.96 / np.sqrt(n) > 0.25 or gdf[a].nunique() < 10:
            continue
        out.append(
            Finding(
                f"none:{a}|{b}",
                "none",
                f"High and low **{nice(a)}** go with about the same **{nice(b)}**.",
                [a, b],
                Trust(
                    "strong" if n >= 300 else "moderate",
                    f"With {n:,} rows, a clear rise or fall would very likely have shown up.",
                ),
                0.3,
                headline=f"{short(a)} tells you little about {short(b)}",
                use=f"Don't use {short(a)} on its own to guess {short(b)}.",
                chart=f.chart,
                technical=f.technical,
            )
        )
    return sorted(out, key=lambda f: f.effect)[:2]
