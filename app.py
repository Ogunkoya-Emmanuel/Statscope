from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from statscope import about as abt
from statscope import ai, ask, charts, ui
from statscope import analysis as an
from statscope import insights as ins
from statscope.loader import SUPPORTED_FORMATS, LoadError, list_sheets, load_file
from statscope.types import KIND_LABELS, KINDS, columns_of, prepare

ROOT = Path(__file__).parent
SAMPLES = {"Student survey": ROOT / "data" / "students.csv", "Online shop sales": ROOT / "data" / "shop_sales.csv"}
LABEL_TO_KIND = {v: k for k, v in KIND_LABELS.items()}
ANALYSABLE = ("numeric", "categorical", "boolean", "datetime", "text")
TOP = 5

st.set_page_config(page_title="Statscope", page_icon="📊", layout="wide", initial_sidebar_state="collapsed")
st.html(ui.css(st.context.theme.type == "dark"))
S = st.session_state


# cached data
@st.cache_data(show_spinner="Reading the file…", max_entries=5)
def cached_load(data: bytes, name: str, sheet: str | None):
    return load_file(data, name, sheet)


@st.cache_data(show_spinner=False, max_entries=5)
def cached_auto_types(raw: pd.DataFrame):
    return {c: p.kind for c, p in prepare(raw)[1].items()}


@st.cache_data(show_spinner="Looking for patterns…", max_entries=5)
def cached_analysis(raw: pd.DataFrame, overrides: tuple, beginner: bool, method: str, merge: bool, name: str):
    df, profiles = prepare(raw, dict(overrides))
    quality = an.quality_report(raw, df, profiles)
    if merge:
        df = ins.merge_label_spellings(df, profiles)
    summaries = {c: an.summarize_column(df[c], p, beginner) for c, p in profiles.items() if p.kind in ANALYSABLE}
    about = abt.describe(profiles, summaries, len(df), name)
    corr = an.correlation_matrix(df, columns_of(profiles, "numeric")[:30], method)
    return (
        df,
        ins.as_groups(df, profiles),
        profiles,
        an.overview(raw, df, profiles),
        quality,
        summaries,
        ins.find_insights(df, profiles, method, about["noun"]),
        corr,
        about,
    )


# gemini
def secret(name: str, default=""):
    try:
        return st.secrets.get(name, os.environ.get(name, default))
    except Exception:
        return os.environ.get(name, default)


KEY, MODEL = str(secret("GEMINI_API_KEY")).strip(), secret("GEMINI_MODEL", ai.DEFAULT_MODEL)


@st.cache_resource
def ai_memory() -> dict:
    """Request count and cached answers, shared across sessions."""
    return {"day": None, "count": 0, "answers": {}}


def use_ai(name: str, fn, *args):
    """Run a Gemini call with caching and usage limits."""
    mem = ai_memory()
    key = name + json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
    if key in mem["answers"]:
        return mem["answers"][key]
    if mem["day"] != date.today():
        mem.update(day=date.today(), count=0)
    if S.get("ai_calls", 0) >= int(secret("AI_SESSION_LIMIT", 15)):
        raise ai.AIError("You've used all the Gemini requests for this visit. Everything else still works.")
    if mem["count"] >= int(secret("AI_DAILY_LIMIT", 100)):
        raise ai.AIError("Today's Gemini requests are used up. Everything else still works.")
    mem["count"] += 1
    S["ai_calls"] = S.get("ai_calls", 0) + 1
    out = fn(*args, KEY, MODEL)
    if len(mem["answers"]) > 200:
        mem["answers"].clear()
    mem["answers"][key] = out
    return out


def show_chart(spec: dict, key: str):
    fig = charts.from_spec(spec, df, gdf, profiles)
    if fig is not None:
        st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


def open_data(name: str, data: bytes):
    for k in [k for k in S if k not in ("ai_calls",)]:
        del S[k]
    S["source"] = (name, data)


# start screen
if "source" not in S:
    left, right = st.columns([1.05, 1], gap="large", vertical_alignment="center")
    with left:
        st.html(
            "" + ui.BRAND + '<h1 class="ss-hero">See what your data says, and how far to trust it.</h1>'
            '<p class="ss-lede">Upload any spreadsheet, survey or data file. Statscope tells you what it is about, then gives you the findings that matter in plain English, '
            "each marked by how strong the evidence is.</p>"
        )
        up = st.file_uploader("Your file", type=list(SUPPORTED_FORMATS), label_visibility="collapsed")
        if up is not None:
            open_data(up.name, up.getvalue())
            st.rerun()
        st.html('<p class="ss-cap">No file ready? Try one of these made-up examples.</p>')
        for box, (label, path) in zip(st.columns(2), SAMPLES.items()):
            if box.button(label, width="stretch"):
                open_data(label + ".csv", path.read_bytes())
                st.rerun()
    with right:
        demo = cached_load(SAMPLES["Student survey"].read_bytes(), "students.csv", None).df
        df, gdf, profiles, *_, demo_found, _, _ = cached_analysis(demo, (), True, "spearman", True, "students.csv")
        with st.container(border=True):
            show_chart(demo_found[0].chart, "demo")
            st.html(ui.finding(demo_found[0].text, demo_found[0].trust, [], headline=demo_found[0].headline))
    st.stop()


# loaded file
name, data = S["source"]
head, tools = st.columns([3, 1.3], vertical_alignment="bottom")
with tools:
    a, b = st.columns(2)
    with a.popover("Settings", width="stretch"):
        beginner = st.toggle(
            "Simple explanations", value=True, key="beginner", help="Turn off to see test names and statistics."
        )
        method = (
            "spearman"
            if st.radio(
                "How to measure links between numbers",
                ["Spearman (recommended)", "Pearson"],
                key="method",
                help="Spearman works for any steady rise or fall and ignores extreme values. Pearson only measures straight lines.",
            ).startswith("Spearman")
            else "pearson"
        )
    if b.button("New file", width="stretch"):
        S.pop("source")
        st.rerun()

sheets = list_sheets(data, name)
sheet = st.selectbox("Sheet", sheets, key="sheet") if len(sheets) > 1 else None
try:
    res = cached_load(data, name, sheet)
except LoadError as e:
    st.error(str(e))
    st.stop()
raw = res.df

okey = f"types::{sheet}"
overrides = S.get(okey, {})
merge = S.get("merge", True)
df, gdf, profiles, ov, quality, summaries, found, corr, about = cached_analysis(
    raw, tuple(sorted(overrides.items())), beginner, method, merge, name
)
columns_info = ai.describe_columns(df, profiles, summaries)
ckey = f"{okey}{sorted(overrides.items())}{method}{merge}"

with head:
    st.html(
        ui.BRAND + f'<h1 class="ss-title">{ui.rich(Path(name).stem)}</h1>'
        f'<p class="ss-sub">{ov["rows"]:,} rows and {ov["columns"]} columns from a {ui.rich(res.file_type)} file</p>'
    )

tab_find, tab_ask, tab_explore, tab_data, tab_export = st.tabs(["Findings", "Ask", "Explore", "Data check", "Export"])


# findings
with tab_find:
    understood = S.get("understood") if S.get("understood_key") == ckey else None
    payload = ai.build_payload(ov["rows"], columns_info, found, S.get("about", ""))

    st.html(f'<div class="ss-about">{ui.rich((understood or {}).get("topic") or about["text"])}</div>')
    with st.expander("What each column means"):
        smart = (understood or {}).get("columns", {})
        st.dataframe(
            pd.DataFrame([{**c, "Meaning": smart.get(c["Column"]) or c["Meaning"]} for c in about["columns"]]),
            hide_index=True,
            width="stretch",
        )
    if KEY:
        with st.expander(
            "Not quite right? Describe your data" if understood else "Get a deeper explanation from Gemini",
            expanded=not understood,
        ):
            about = st.text_area(
                "Tell Gemini what this data is about (optional)",
                key="about",
                max_chars=600,
                height=80,
                placeholder="For example: 200 customers of a shopping mall, with their income and spending. To ask a question, use the Ask tab.",
            )
            if st.button("Update the explanation" if understood else "Explain with Gemini", type="primary"):
                try:
                    with st.spinner("Gemini is reading the results. This can take up to a minute or two…"):
                        S["understood"] = use_ai("understand", ai.understand, payload)
                    S["understood_key"] = ckey
                    st.rerun()
                except ai.AIError as e:
                    st.warning(str(e))
            st.caption(
                "Sends Google the column names, group names and calculated results below. Your rows, comments and ID numbers are "
                "not sent. On Gemini's free plan, Google may use what is sent to improve its products."
            )
            if st.toggle("Show exactly what is sent", key="show_payload"):
                st.json(payload, expanded=1)
    if understood and understood["rejected"]:
        st.caption(
            f"Gemini's wording for {understood['rejected']} finding(s) was dropped because it used numbers Statscope didn't calculate."
        )

    if not found:
        st.info(
            "No reliable patterns were found. That can be a real answer: these columns may simply not be linked. "
            "Try the Explore tab to look at any two columns."
        )
    ai_items = {i["index"]: i for i in understood["insights"]} if understood else {}
    order = list(ai_items) + [i for i in range(len(found)) if i not in ai_items]

    def show_finding(i: int, first: bool):
        f = found[i]
        if not first:
            st.html('<hr class="ss-rule">')
        words, pic = st.columns([1.15, 1], gap="large", vertical_alignment="center")
        with words:
            st.html(ui.finding(f.text, f.trust, f.traps, ai_items.get(i), f.headline, f.use))
            if not beginner:
                st.caption(ui.md(f.technical))
        with pic:
            show_chart(f.chart, f"find-{i}")
        if f.table is not None:
            st.html(ui.table(f.table))

    for n, i in enumerate(order[:TOP]):
        show_finding(i, n == 0)
    if len(order) > TOP:
        with st.expander(f"{len(order) - TOP} more finding{'s' if len(order) > TOP + 1 else ''}"):
            for n, i in enumerate(order[TOP : TOP + 15]):
                show_finding(i, n == 0)


# ask
with tab_ask:
    st.subheader("Ask a question about your data")
    ideas = (
        understood["questions"] if understood and understood["questions"] else ask.suggest_questions(profiles, found)
    )[:4]

    def pick():
        if S.get("idea"):
            S["question"] = S["idea"]
            S["asked"] = S["idea"]

    def submit():
        S["asked"] = S.get("question", "")
        S["idea"] = None

    st.text_input(
        "Question",
        key="question",
        on_change=submit,
        label_visibility="collapsed",
        max_chars=400,
        placeholder="Type a question and press Enter",
    )
    if ideas:
        st.pills("Ideas", ideas, key="idea", on_change=pick, label_visibility="collapsed")
    if not KEY:
        st.caption("Use your column names in the question. With a Gemini key added, you can ask in any words you like.")

    question = (S.get("asked") or "").strip()
    if question:
        topic = (understood or {}).get("topic", "") or S.get("about", "")
        plan, note = None, ""
        if KEY:
            try:
                with st.spinner("Working out how to answer…"):
                    plan = use_ai("plan", ai.plan_question, question, columns_info, topic)
            except ai.AIError as e:
                note = f"{e} Matched your words to column names instead."
        try:
            answer = ask.run_plan(plan or ask.guess_plan(question, profiles), df, profiles, method)
            words = ""
            if KEY and plan:
                try:
                    with st.spinner("Writing the answer…"):
                        words = use_ai("explain", ai.explain_answer, question, answer.facts(), topic)
                    note = (
                        ""
                        if words
                        else "Gemini's wording was dropped because it used numbers Statscope didn't calculate."
                    )
                except ai.AIError as e:
                    note = str(e)
            left, right = st.columns([1.15, 1], gap="large")
            with left:
                extra = f'<div class="ss-find"><p class="plain">{ui.rich(words)}</p></div>' if words else ""
                st.html(extra + ui.finding(answer.text, answer.trust, answer.traps))
                st.caption(
                    ui.md(answer.plan + "." + (f" {answer.technical}" if not beginner and answer.technical else ""))
                )
            with right:
                only = plan and plan.get("filter")
                if only and answer.chart.get("type") != "bars":
                    st.caption("No chart is shown because your question used only some of the rows.")
                else:
                    show_chart(answer.chart, "ask-chart")
            if answer.table is not None:
                st.html(ui.table(answer.table.head(30)))
        except ask.AskError as e:
            st.info(str(e))
        if note:
            st.caption(note)


# explore
with tab_explore:
    analysable = [c for c, p in profiles.items() if p.kind in ANALYSABLE]
    label = lambda c: f"{c} ({KIND_LABELS[profiles[c].kind].lower()})"
    if not analysable:
        st.info("No columns that can be analysed were found.")
    else:
        c1, c2 = st.columns(2)
        a = c1.selectbox("Column", analysable, format_func=label)
        usable = [c for c in analysable if c != a and profiles[c].kind != "text"] if profiles[a].kind != "text" else []
        b = c2.selectbox(
            "Compare with",
            [None] + usable,
            format_func=lambda c: "Nothing, just describe it" if c is None else label(c),
        )
        p, summ = profiles[a], summaries[a]
        if b is None:
            st.markdown(ui.md(summ["insight"]))
            if summ.get("missing"):
                st.caption(f"{summ['missing']:,} empty cell(s) were left out.")
            fig = charts.for_column(df, profiles, a)
            if fig is not None:
                st.plotly_chart(fig, width="stretch", key="col-main")
            if p.kind == "numeric":
                with st.expander("All the statistics"):
                    st.plotly_chart(charts.box(df[a], a), width="stretch", key="col-box")
                    f = lambda v: an.fmt_num(v, p)
                    st.dataframe(
                        pd.DataFrame(
                            {
                                "Statistic": [
                                    "Count",
                                    "Mean (average)",
                                    "Median (typical)",
                                    "Standard deviation",
                                    "Minimum",
                                    "Q1 (25%)",
                                    "Q3 (75%)",
                                    "Maximum",
                                    "Skewness",
                                    "Outliers (1.5×IQR)",
                                    "Shapiro–Wilk p (normality)",
                                ],
                                "Value": [
                                    f"{summ['n']:,}",
                                    *(f(summ[k]) for k in ("mean", "median", "std", "min", "q1", "q3", "max")),
                                    "–" if pd.isna(summ["skew"]) else f"{summ['skew']:.2f}",
                                    str(summ["outlier_count"]),
                                    "–" if pd.isna(summ["normal_p"]) else f"{summ['normal_p']:.3g}",
                                ],
                            }
                        ),
                        hide_index=True,
                        width="stretch",
                    )
            elif p.kind == "datetime" and summ["span_days"] >= 7:
                st.plotly_chart(charts.weekday_bars(summ), width="stretch", key="col-week")
            elif p.kind == "text":
                with st.expander("Example entries"):
                    for ex in summ["examples"]:
                        st.text(ex)
            if p.notes:
                st.caption(ui.md(" ".join(p.notes)))
        else:
            f = ins.compare(gdf, profiles, a, b, method, ins.context_for(gdf, profiles))
            if f:
                st.html(ui.finding(f.text, f.trust, f.traps, None, f.headline, f.use))
                if not beginner:
                    st.caption(ui.md(f.technical))
                show_chart(f.chart, "pair")
            elif (
                "datetime" in (profiles[a].kind, profiles[b].kind)
                and profiles[a].kind != profiles[b].kind
                and "numeric" not in (profiles[a].kind, profiles[b].kind)
            ):
                d_col, other = (a, b) if profiles[a].kind == "datetime" else (b, a)
                d = gdf[[d_col, other]].dropna()
                per = an.pick_period(d[d_col].max() - d[d_col].min())
                counts = (
                    d.assign(period=d[d_col].dt.to_period(per).dt.to_timestamp())
                    .groupby(["period", other])
                    .size()
                    .reset_index(name="rows")
                )
                st.plotly_chart(
                    px.bar(counts, x="period", y="rows", color=other, color_discrete_sequence=charts.PALETTE),
                    width="stretch",
                    key="pair-time",
                )
            else:
                st.info("These two columns can't be compared. There may be too few rows, or too many different groups.")
    if corr is not None:
        with st.expander("Compare all number columns at once"):
            st.caption(
                "Green means two columns rise together. Purple means one rises as the other falls. Paler is weaker."
            )
            st.plotly_chart(charts.correlation_heatmap(corr), width="stretch", key="corr")


# data check
with tab_data:
    if not quality["issues"] and not quality["missing"]:
        st.success("No missing values or obvious problems found.")
    spelled = [c for c in columns_of(profiles, "categorical") if an.inconsistent_labels(prepare(raw[[c]])[0][c])]
    for issue in quality["issues"]:
        if "written differently" in issue["text"] and merge:
            continue
        (st.warning if issue["level"] == "warning" else st.info)(ui.md(issue["text"]))
    if spelled:
        st.toggle(
            "Treat different spellings as the same group (such as Lagos and lagos)",
            value=True,
            key="merge",
            help=f"Affects: {', '.join(spelled)}",
        )
    if quality["missing"]:
        st.subheader("Missing values")
        st.write(
            f"{quality['rows_with_missing']:,} of {ov['rows']:,} rows have at least one empty cell. "
            "The more a column is missing, the less its results can be trusted."
        )
        st.plotly_chart(charts.missing_bars(quality["missing"]), width="stretch", key="missing")
    out = [(c, s) for c, s in summaries.items() if profiles[c].kind == "numeric" and s["outlier_count"]]
    if out:
        st.subheader("Values far from the rest")
        st.caption("These can be real, such as a very big order, or mistakes, such as an extra zero.")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Column": c,
                        "How many": s["outlier_count"],
                        "Usual range": f"{an.fmt_num(s['outlier_low'], profiles[c])} to {an.fmt_num(s['outlier_high'], profiles[c])}",
                        "Most extreme": ", ".join(an.fmt_num(v, profiles[c]) for v in s["outlier_examples"][:3]),
                    }
                    for c, s in out
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    st.subheader("Column types")
    st.caption("Statscope guessed what each column holds. Change any that are wrong and every result updates.")
    auto = cached_auto_types(raw)
    edited = st.data_editor(
        pd.DataFrame(
            {
                "Column": list(auto),
                "Type": [KIND_LABELS[k] for k in auto.values()],
                "Filled": [f"{an.pct(df[c].notna().sum(), len(df)):.0f}%" for c in auto],
                "Notes": [" ".join(profiles[c].notes) for c in auto],
            }
        ),
        hide_index=True,
        width="stretch",
        disabled=["Column", "Filled", "Notes"],
        key=f"editor::{okey}",
        column_config={
            "Type": st.column_config.SelectboxColumn(
                options=[KIND_LABELS[k] for k in KINDS if k != "empty"], required=True
            )
        },
    )
    new = {r.Column: LABEL_TO_KIND[r.Type] for r in edited.itertuples() if LABEL_TO_KIND[r.Type] != auto[r.Column]}
    if new != overrides:
        S[okey] = new
        st.rerun()
    with st.expander("See the first 100 rows"):
        st.dataframe(raw.head(100), width="stretch")
    if res.notes:
        with st.expander("How the file was read"):
            for n in res.notes:
                st.markdown("- " + ui.md(n))


# export
with tab_export:
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Report")
        st.write("A PDF that starts with what the data is about and the key findings, then the details.")
        if st.button("Create PDF", type="primary"):
            try:
                from statscope.report import build_pdf

                cards = [(found[i], ai_items.get(i)) for i in order[:8]]
                topic = (understood or {}).get("topic") or about["text"]
                with st.spinner("Creating the PDF…"):
                    S["pdf"] = (
                        ckey + str(beginner),
                        build_pdf(name, topic, ov, quality, profiles, df, gdf, summaries, cards),
                    )
            except Exception as e:
                st.error(f"The PDF could not be created: {e}")
        if S.get("pdf", (None,))[0] == ckey + str(beginner):
            st.download_button(
                "Download PDF", S["pdf"][1], file_name=f"{Path(name).stem} report.pdf", mime="application/pdf"
            )
    with c2:
        st.subheader("Clean data")
        st.write("Your data as a CSV, with money, percentages, dates and spellings tidied up.")
        st.download_button(
            "Download CSV",
            df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{Path(name).stem} clean.csv",
            mime="text/csv",
        )
