import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from statscope import analysis as an
from statscope import insights as ins
from statscope.loader import LoadError, list_sheets, load_file
from statscope.report import build_pdf
from statscope.types import prepare

ROOT = Path(__file__).resolve().parents[1]

SAMPLE = pd.DataFrame(
    {
        "id": range(1, 31),
        "amount": [f"₦{x:,}" for x in range(1000, 31000, 1000)],
        "score": np.linspace(40, 90, 30).round(1),
        "group": ["A", "B", "C"] * 10,
        "paid": ["Yes", "No"] * 15,
        "when": pd.date_range("2024-01-01", periods=30).strftime("%Y-%m-%d"),
    }
)


def kinds(df):
    return {c: p.kind for c, p in prepare(df)[1].items()}


@pytest.mark.parametrize("ext", ["csv", "tsv", "xlsx", "json", "jsonl", "parquet", "dta"])
def test_every_format_loads(ext, tmp_path):
    path = tmp_path / f"data.{ext}"
    df = SAMPLE.copy()
    if ext == "csv":
        df.to_csv(path, index=False)
    elif ext == "tsv":
        df.to_csv(path, sep="\t", index=False)
    elif ext == "xlsx":
        df.to_excel(path, index=False)
    elif ext == "json":
        path.write_text(df.to_json(orient="records", force_ascii=False), encoding="utf-8")
    elif ext == "jsonl":
        df.to_json(path, orient="records", lines=True, force_ascii=False)
    elif ext == "parquet":
        df.to_parquet(path)
    elif ext == "dta":
        df.drop(columns=["amount"]).to_stata(path, write_index=False)
    res = load_file(path.read_bytes(), path.name)
    assert len(res.df) == 30


def test_semicolon_csv_and_latin1():
    data = "name;price\nCafé;1,5\nBar;2\n".encode("latin-1")
    res = load_file(data, "x.csv")
    assert list(res.df.columns) == ["name", "price"]
    assert any("encoding" in n for n in res.notes)


def test_json_nested_under_key():
    data = json.dumps({"status": "ok", "data": [{"a": 1, "b": {"c": 2}}, {"a": 3, "b": {"c": 4}}]}).encode()
    df = load_file(data, "api.json").df
    assert "b.c" in df.columns


def test_excel_sheets_and_title_row(tmp_path):
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as w:
        SAMPLE.to_excel(w, sheet_name="Sales", index=False, startrow=2)
        SAMPLE.head(5).to_excel(w, sheet_name="Other", index=False)
    data = path.read_bytes()
    assert list_sheets(data, "book.xlsx") == ["Sales", "Other"]
    assert load_file(data, "book.xlsx", "Other").df.shape[0] == 5
    assert "score" in load_file(data, "book.xlsx", "Sales").df.columns


def test_bad_files_give_friendly_errors():
    with pytest.raises(LoadError):
        load_file(b"", "empty.csv")
    with pytest.raises(LoadError):
        load_file(b"hello", "x.pdf")
    with pytest.raises(LoadError):
        load_file(b"not really excel", "x.xlsx")


def test_types_detected():
    k = kinds(SAMPLE)
    assert k == {
        "id": "id",
        "amount": "numeric",
        "score": "numeric",
        "group": "categorical",
        "paid": "boolean",
        "when": "datetime",
    }


def test_unique_measurements_are_not_ids():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"price": rng.random(100) * 1000, "humidity": rng.random(100), "paid_amount": rng.integers(1, 50, 100)}
    )
    assert set(kinds(df).values()) == {"numeric"}


def test_id_like_columns():
    df = pd.DataFrame(
        {
            "CustomerID": range(500, 560),
            "matric_no": range(210000001, 210000061),
            "code": [f"TX-{i}" for i in range(60)],
            "store_id": [1, 2, 3] * 20,
        }
    )
    k = kinds(df)
    assert k["CustomerID"] == k["matric_no"] == k["code"] == "id"
    assert k["store_id"] == "categorical"


def test_messy_numbers_and_missing_tokens():
    df = pd.DataFrame({"v": ["1,200", "N/A", "(300)", "45%", "2k", "-", "7"] * 3})
    conv, prof = prepare(df)
    assert prof["v"].kind == "numeric"
    assert conv["v"].tolist()[:7] == [1200, None, -300, 45, 2000, None, 7] or conv["v"].fillna(-1).tolist()[:7] == [
        1200,
        -1,
        -300,
        45,
        2000,
        -1,
        7,
    ]


def test_day_first_dates():
    df = pd.DataFrame({"d": ["25/12/2024", "01/02/2025", "15/03/2025"] * 4})
    conv, prof = prepare(df)
    assert prof["d"].kind == "datetime"
    assert conv["d"].iloc[1].month == 2


def test_weekday_names_are_not_dates():
    assert kinds(pd.DataFrame({"day": ["Mon", "Tue", "Wed"] * 5}))["day"] == "categorical"


def test_override():
    _, prof = prepare(SAMPLE, {"score": "categorical"})
    assert prof["score"].kind == "categorical"


def test_skew_message_only_when_really_skewed():
    df, prof = prepare(pd.DataFrame({"x": [1, 2, 3, 4, 5.0001, 3, 2, 4]}))
    text = an.numeric_summary(df["x"], prof["x"])["insight"]
    assert "pull the average" not in text


def test_negative_values_do_not_break_spread():
    df, prof = prepare(pd.DataFrame({"temp": [-10, -9, -8, -11.0, -9.5, -10.2, -8.8, -9.9]}))
    assert "typical" in an.numeric_summary(df["temp"], prof["temp"])["insight"]


def test_relationship_tests():
    rng = np.random.default_rng(1)
    x = rng.normal(size=200)
    df = pd.DataFrame(
        {
            "x": x,
            "y": 2 * x + rng.normal(scale=0.3, size=200),
            "g": np.where(x > 0, "high", "low"),
            "h": np.where(x > 0, "up", "down"),
        }
    )
    assert an.numeric_pairs(df, ["x", "y"])[0]["strength"] == "strong"
    assert an.num_cat_test(df, "x", "g")["p"] < 0.001
    assert an.cat_cat_test(df, "g", "h")["effect"] > 0.9


def test_pdf_builds_with_naira():
    raw = SAMPLE
    df, prof = prepare(raw)
    summaries = {c: an.summarize_column(df[c], p) for c, p in prof.items() if p.kind != "id"}
    pdf = build_pdf(
        "test",
        "About **this** (₦5,000)",
        an.overview(raw, df, prof),
        an.quality_report(raw, df, prof),
        prof,
        df,
        ins.as_groups(df, prof),
        summaries,
        [(f, None) for f in ins.find_insights(df, prof)],
    )
    assert pdf[:4] == b"%PDF"


def test_samples_load():
    for f in (ROOT / "data").glob("*.csv"):
        res = load_file(f.read_bytes(), f.name)
        _, prof = prepare(res.df)
        assert sum(p.kind == "numeric" for p in prof.values()) >= 3
