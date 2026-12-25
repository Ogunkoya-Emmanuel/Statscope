import numpy as np
import pandas as pd

from statscope import about, ai
from statscope import analysis as an
from statscope import insights as ins
from statscope.report import build_pdf
from statscope.types import prepare


def found(df, kind):
    return [f for f in ins.find_insights(*prepare(df)) if f.kind == kind]


def intro(df, name="data.csv"):
    df, prof = prepare(df)
    summ = {
        c: an.summarize_column(df[c], p)
        for c, p in prof.items()
        if p.kind in ("numeric", "categorical", "boolean", "datetime", "text")
    }
    return about.describe(prof, summ, len(df), name)


def test_real_groups_are_found_and_counted():
    rng = np.random.default_rng(0)
    spots = [(20, 20), (20, 80), (50, 50), (80, 20), (80, 80)]
    pts = np.vstack([rng.normal(s, 5, (50, 2)) for s in spots])
    g = found(pd.DataFrame(pts, columns=["income", "spending"]), "groups")
    assert g and "5 distinct groups" in g[0].headline and len(g[0].table) == 5


def test_no_groups_in_shapeless_data():
    hits = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        blob, flat, tail = rng.normal(size=(200, 2)), rng.uniform(size=(200, 2)), rng.lognormal(size=(200, 2))
        hits += sum(bool(found(pd.DataFrame(d, columns=["a", "b"]), "groups")) for d in (blob, flat, tail))
    assert hits <= 1


def test_curved_link():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 400)
    c = found(pd.DataFrame({"stress": x, "score": 50 - 2 * (x - 5) ** 2 + rng.normal(0, 4, 400)}), "curve")
    assert c and "peaks" in c[0].headline


def test_words_linked_to_rating():
    rng = np.random.default_rng(0)
    late = rng.random(200) < 0.4
    df = pd.DataFrame(
        {
            "review": np.where(late, "My parcel arrived very late again", "Lovely product and quick service here"),
            "rating": np.where(late, rng.integers(1, 3, 200), rng.integers(4, 6, 200)),
        }
    )
    w = found(df, "word")
    assert w
    payload = ai.build_payload(200, [], ins.find_insights(*prepare(df)))
    assert "mentions" not in str(payload)


def test_busy_day():
    days = pd.date_range("2025-01-01", periods=300)
    dates = [d for d in days for _ in range(4 if d.day_name() == "Saturday" else 1)]
    b = found(pd.DataFrame({"order_date": dates, "n": range(len(dates))}), "busy")
    assert b and "Saturday" in b[0].headline


def test_description_names_the_subject():
    n = 40
    a = intro(
        pd.DataFrame(
            {
                "PatientID": range(n),
                "blood_pressure": np.random.rand(n),
                "glucose": np.random.rand(n),
                "diagnosis": ["x", "y"] * 20,
            }
        )
    )
    assert "health" in a["text"] and a["noun"] == "patients"


def test_description_admits_when_it_does_not_know():
    a = intro(pd.DataFrame({"v1": np.random.rand(40), "v2": np.random.rand(40), "q": ["a", "b"] * 20}))
    assert not a["known"] and "don't reveal" in a["text"] and a["noun"] == "rows"


def test_odd_datasets_do_not_crash():
    rng = np.random.default_rng(0)
    sets = [
        pd.DataFrame({"a": [1, 2, 3]}),
        pd.DataFrame({"only": ["x", "y"] * 30}),
        pd.DataFrame({"a": [np.nan] * 40, "b": [5] * 40, "c": rng.random(40)}),
        pd.DataFrame({"note": ["some long sentence written here"] * 20 + ["another different sentence is here"] * 20}),
        pd.DataFrame({"when": pd.date_range("2024-01-01", periods=70), "x <b>&": rng.random(70)}),
        pd.DataFrame(rng.random((60, 30)), columns=[f"col{i}" for i in range(30)]),
    ]
    for raw in sets:
        df, prof = prepare(raw)
        summ = {
            c: an.summarize_column(df[c], p)
            for c, p in prof.items()
            if p.kind in ("numeric", "categorical", "boolean", "datetime", "text")
        }
        info = about.describe(prof, summ, len(df), "x.csv")
        cards = [(f, None) for f in ins.find_insights(df, prof, "spearman", info["noun"])][:8]
        assert (
            build_pdf(
                "x",
                info["text"],
                an.overview(raw, df, prof),
                an.quality_report(raw, df, prof),
                prof,
                df,
                ins.as_groups(df, prof),
                summ,
                cards,
            )[:4]
            == b"%PDF"
        )
