import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from statscope import ai, ask, ui
from statscope import analysis as an
from statscope import insights as ins
from statscope.loader import load_file
from statscope.types import prepare

ROOT = Path(__file__).resolve().parents[1]


def sample(name):
    f = ROOT / "data" / f"{name}.csv"
    return prepare(load_file(f.read_bytes(), f.name).df)


def test_random_data_gives_almost_no_findings():
    rng = np.random.default_rng(3)
    total = 0
    for _ in range(10):
        df = pd.DataFrame(rng.normal(size=(200, 8)), columns=list("abcdefgh")).assign(
            g=rng.choice(["x", "y", "z"], 200)
        )
        total += len(ins.find_insights(*prepare(df)))
    assert total <= 3


def test_reversal_inside_groups_is_flagged():
    rng = np.random.default_rng(0)
    parts = []
    for i, g in enumerate("ABC"):
        x = rng.normal(i * 5, 1, 80)
        parts.append(pd.DataFrame({"x": x, "y": i * 10 - 1.2 * (x - i * 5) + rng.normal(0, 0.5, 80), "team": g}))
    found = ins.find_insights(*prepare(pd.concat(parts, ignore_index=True)))
    link = next(f for f in found if set(f.columns) == {"x", "y"})
    assert any("reverses" in t for t in link.traps)


def test_third_column_that_explains_a_link_is_flagged():
    rng = np.random.default_rng(1)
    heat = rng.normal(30, 5, 400)
    df = pd.DataFrame(
        {"heat": heat, "icecream": heat * 2 + rng.normal(0, 3, 400), "drowning": heat + rng.normal(0, 2, 400)}
    )
    link = next(f for f in ins.find_insights(*prepare(df)) if set(f.columns) == {"icecream", "drowning"})
    assert any("heat" in t for t in link.traps)


def test_calculated_columns_and_extreme_value():
    found = ins.find_insights(*sample("shop_sales"))
    assert any(f.kind == "extreme" and "₦2,450,000" in f.text for f in found[:5])
    assert not any("arithmetic" in t for f in found for t in f.traps)


def test_small_groups_are_weak_evidence():
    assert ins.judge(0.001, 200, 6).level == "weak"
    assert ins.judge(0.2, 5000).level == "weak"


def test_spellings_are_merged():
    df, prof = sample("shop_sales")
    assert "lagos" in set(df["state"]) and "lagos" not in set(ins.merge_label_spellings(df, prof)["state"])


@pytest.mark.parametrize(
    "q, analysis, cols",
    [
        ("Does study time affect CGPA?", "relationship", ["study_hours_per_day", "cgpa"]),
        ("What affects cgpa?", "drivers", ["cgpa"]),
        ("Which department has the highest cgpa?", "ranking", ["department", "cgpa"]),
        ("How has cgpa changed over time?", "trend", ["survey_date", "cgpa"]),
        ("What is the meaning of life?", "unsupported", []),
    ],
)
def test_questions_without_ai(q, analysis, cols):
    plan = ask.guess_plan(q, sample("students")[1])
    assert (plan["analysis"], plan["columns"]) == (analysis, cols)


def test_filter_and_bad_plans():
    df, prof = sample("students")
    flt = {"column": "department", "op": "equals", "value": "statistics"}
    a = ask.run_plan({"analysis": "ranking", "columns": ["level", "cgpa"], "agg": "mean", "filter": flt}, df, prof)
    assert "department is statistics" in a.plan
    for bad in (
        {"analysis": "drivers", "columns": ["nope"]},
        {"analysis": "delete", "columns": ["cgpa"]},
        {"analysis": "summary", "columns": ["matric_no"]},
        {"analysis": "summary", "columns": ["cgpa"], "filter": {"column": "cgpa", "op": "above", "value": "lots"}},
    ):
        with pytest.raises(ask.AskError):
            ask.run_plan(bad, df, prof)


FACTS = "The typical cgpa is 4.06 for Yes and 3.23 for No. One total of ₦2,450,000. 18% of 150 rows. Level 300L."


@pytest.mark.parametrize(
    "text",
    [
        "About 4.1 against 3.2",
        "₦2.45 million",
        "18% of rows",
        "300L students",
        "No figures at all",
        "The two groups differ",
    ],
)
def test_true_numbers_pass(text):
    assert ai.unknown_numbers(text, FACTS) == []


@pytest.mark.parametrize(
    "text",
    [
        "It is 0.83 higher",
        "3.7 on average",
        "twice as high",
        "seventy students",
        "₦3 million",
        "one in five students",
        "19%",
    ],
)
def test_invented_numbers_are_caught(text):
    assert ai.unknown_numbers(text, FACTS)


def make_payload():
    df, prof = sample("students")
    summ = {
        c: an.summarize_column(df[c], p)
        for c, p in prof.items()
        if p.kind in ("numeric", "categorical", "boolean", "datetime", "text")
    }
    return df, ai.build_payload(len(df), ai.describe_columns(df, prof, summ), ins.find_insights(df, prof))


def test_no_ids_or_comments_are_sent():
    df, payload = make_payload()
    sent = json.dumps(payload, ensure_ascii=False)
    assert not any(str(v).removesuffix(".0") in sent for v in df["matric_no"])
    assert not any(str(v) in sent for v in df["comment"].dropna().unique())


def test_made_up_or_borrowed_numbers_drop_the_insight():
    _, payload = make_payload()
    good = dict(
        finding_id="F1",
        headline="More study goes with better grades",
        meaning="It rises from 2.92 to 3.76.",
        caution="",
        next_step="",
    )
    out = ai.clean_understanding(
        {
            "topic": "A survey of 150 students",
            "questions": ["What affects cgpa?"],
            "insights": [
                good,
                good,
                {**good, "finding_id": "F2", "meaning": "Scores are 95% better."},
                {**good, "finding_id": "F3", "meaning": "It is 4.06."},
                {**good, "finding_id": "F99"},
            ],
        },
        payload,
    )
    assert [i["index"] for i in out["insights"]] == [0]
    assert out["rejected"] == 2


class Reply:
    def __init__(self, code, body):
        self.status_code, self._body, self.text = code, body, json.dumps(body)

    def json(self):
        return self._body


def test_key_is_only_in_the_header(monkeypatch):
    seen = {}

    def post(url, json, timeout, headers):
        seen.update(url=url, body=str(json), headers=headers)
        return Reply(
            200, {"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": '{"a": 1}'}]}}]}
        )

    monkeypatch.setattr(ai.requests, "post", post)
    assert ai.call("hi", {}, "SECRET") == {"a": 1}
    assert "SECRET" not in seen["url"] + seen["body"] and seen["headers"]["x-goog-api-key"] == "SECRET"


@pytest.mark.parametrize("code", [400, 401, 404, 429, 500])
def test_errors_are_friendly_and_hide_the_key(monkeypatch, code):
    monkeypatch.setattr(ai.time, "sleep", lambda s: None)
    monkeypatch.setattr(ai.requests, "post", lambda *a, **k: Reply(code, {"error": {"message": "bad SECRET"}}))
    with pytest.raises(ai.AIError) as e:
        ai.call("hi", {}, "SECRET")
    assert "SECRET" not in str(e.value)


def test_models_without_the_thinking_setting_still_work(monkeypatch):
    sent = []

    def post(url, json, timeout, headers):
        sent.append("thinkingConfig" in json["generationConfig"])
        if sent[-1]:
            return Reply(400, {"error": {"message": "Thinking level is not supported for this model."}})
        return Reply(200, {"candidates": [{"content": {"parts": [{"text": '{"a": 1}'}]}}]})

    monkeypatch.setattr(ai.requests, "post", post)
    assert ai.call("hi", {}, "k") == {"a": 1} and sent == [True, False]


def test_one_retry_when_gemini_is_busy(monkeypatch):
    replies = [Reply(503, {}), Reply(200, {"candidates": [{"content": {"parts": [{"text": '{"a": 1}'}]}}]})]
    monkeypatch.setattr(ai.time, "sleep", lambda s: None)
    monkeypatch.setattr(ai.requests, "post", lambda *a, **k: replies.pop(0))
    assert ai.call("hi", {}, "k") == {"a": 1}


OK = {"candidates": [{"content": {"parts": [{"text": '{"a": 1}'}]}}]}


def test_busy_model_is_replaced_by_a_spare(monkeypatch):
    ai._last_good.clear()
    monkeypatch.setattr(ai.time, "sleep", lambda s: None)
    monkeypatch.setattr(ai.requests, "post", lambda url, **k: Reply(200, OK) if "lite" in url else Reply(503, {}))
    assert ai.call("hi", {}, "k") == {"a": 1}
    assert "lite" in ai._last_good[ai.DEFAULT_MODEL]
    ai._last_good.clear()


def test_slow_model_is_replaced_by_a_spare(monkeypatch):
    def post(url, **k):
        if ai.DEFAULT_MODEL in url:
            raise ai.requests.ReadTimeout()
        return Reply(200, OK)

    ai._last_good.clear()
    monkeypatch.setattr(ai.requests, "post", post)
    assert ai.call("hi", {}, "k") == {"a": 1}
    ai._last_good.clear()


def test_age_groups():
    df = pd.DataFrame({"Age": np.tile(np.arange(20, 60), 5), "Spending Score": 0.0})
    df["Spending Score"] = np.where(df["Age"].between(30, 39), 80, 40) + np.random.default_rng(0).normal(0, 5, 200)
    df, prof = prepare(df)
    for plan in (
        ask.guess_plan("Which age group spends more?", prof),
        {"analysis": "ranking", "columns": ["Age", "Spending Score"]},
    ):
        a = ask.run_plan(plan, df, prof)
        assert "**30 to 39** has the highest" in a.text


def test_top_two_groups_can_be_too_close_to_call():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "team": np.repeat(["A", "B", "C"], 60),
            "score": np.r_[rng.normal(70, 8, 60), rng.normal(70, 8, 60), rng.normal(40, 8, 60)],
        }
    )
    df, prof = prepare(df)
    a = ask.run_plan({"analysis": "ranking", "columns": ["team", "score"]}, df, prof)
    assert any("too close to call" in t for t in a.traps)


def test_html_in_data_is_escaped():
    assert "<script>" not in ui.rich("**<script>alert(1)</script>**")
