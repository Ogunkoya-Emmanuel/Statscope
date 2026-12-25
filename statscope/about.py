"""Guess the subject of a dataset from its column names, labels and file name."""

from __future__ import annotations

import re
from pathlib import Path

from . import analysis as an
from .analysis import nice
from .insights import is_outcome
from .types import ColumnProfile, columns_of, name_tokens

TOPICS = {
    "student performance and school life": (
        "student",
        "student matric cgpa gpa exam test grade study attendance course department faculty school teacher class lecture semester scholarship marks math reading level university",
    ),
    "sales and orders": (
        "sale",
        "order sales product price quantity discount invoice revenue profit sku store shop delivery shipping payment category item cart total unit bill",
    ),
    "customers and how they spend": (
        "customer",
        "customer spending income loyalty purchase churn segment membership subscription tenure visits mall client contract",
    ),
    "restaurant bills and tips": ("bill", "tip bill smoker dinner lunch table restaurant menu waiter meal party"),
    "health and patients": (
        "patient",
        "patient diagnosis disease blood pressure bmi glucose cholesterol heart hospital doctor symptom treatment insulin pregnancies diabetes smoker weight stroke medication",
    ),
    "staff and jobs": (
        "employee",
        "employee salary hire department job manager attrition overtime staff wage role promotion experience leave payroll title",
    ),
    "money and transactions": (
        "transaction",
        "transaction balance account loan credit debit bank interest amount default withdrawal deposit narration payment merchant fraud",
    ),
    "insurance policies and claims": (
        "policy",
        "policy premium claim insured insurance sum assured policyholder broker underwriting lapse reserve",
    ),
    "houses and property": (
        "property",
        "house bedrooms bathrooms sqft rent property area garage floor location neighborhood neighbourhood price landlord apartment",
    ),
    "farming and crops": (
        "farm record",
        "crop yield farm rainfall soil fertilizer harvest hectare irrigation seed livestock maize rice",
    ),
    "market and food prices": (
        "price record",
        "market commodity price food unit state lga vendor rice beans garri tomato kg date",
    ),
    "weather": (
        "reading",
        "temperature humidity rainfall wind weather pressure precipitation cloud sunshine forecast station",
    ),
    "cars and vehicles": (
        "vehicle",
        "mpg cylinders horsepower engine car mileage fuel displacement acceleration vehicle transmission brand model origin weight",
    ),
    "travel and passengers": (
        "passenger",
        "passenger flight fare ticket cabin embarked airline airport departure arrival destination trip survived boarding sibsp parch deck pclass",
    ),
    "football and sport": (
        "match",
        "team goals match player league season score home away assists club shots win referee",
    ),
    "animals and wildlife": (
        "animal",
        "species island bill flipper body mass bird animal breed habitat wing beak penguin",
    ),
    "plants and flowers": ("plant", "sepal petal species leaf flower plant stem root"),
    "people and population": (
        "person",
        "population birth death fertility household census age sex marital region literacy migration mortality",
    ),
    "a survey or questionnaire": (
        "response",
        "survey agree satisfaction question response respondent opinion rating likert feedback timestamp",
    ),
    "a website or app": (
        "visit",
        "clicks sessions pageviews bounce visitor conversion impressions campaign ads device browser url views followers likes",
    ),
    "gemstones and jewellery": ("stone", "carat cut clarity gem diamond stone colour color depth table"),
}
ROW_WORDS = {
    "matric": "student",
    "passenger": "passenger",
    "txn": "transaction",
    "trans": "transaction",
    "emp": "employee",
    "cust": "customer",
    "prod": "product",
    "inv": "invoice",
    "acct": "account",
    "reg": "student",
}
NOT_ROWS = {
    "data",
    "dataset",
    "results",
    "stats",
    "statistics",
    "analysis",
    "news",
    "series",
    "details",
    "samples",
    "files",
    "records",
    "sales",
    "rows",
    "columns",
    "class",
    "status",
    "diabetes",
    "business",
    "report",
    "clean",
    "address",
    "series",
}
GLOSSARY = {
    "cgpa": "overall grade point average",
    "gpa": "grade point average",
    "mpg": "miles per gallon, a measure of fuel use",
    "bmi": "body mass index, weight compared with height",
    "sibsp": "number of brothers, sisters or spouses aboard",
    "parch": "number of parents or children aboard",
    "pclass": "ticket class",
    "embarked": "port where they boarded",
    "tenure": "how long they have stayed",
    "churn": "whether they left",
    "attrition": "whether they left the job",
    "carat": "weight of the stone",
    "displacement": "engine size",
    "horsepower": "engine power",
    "premium": "price of the insurance",
    "claim": "money asked for under a policy",
    "qty": "how many",
    "quantity": "how many",
    "attendance": "how often they attend",
    "narration": "bank's description of the transaction",
    "sku": "product code",
    "lga": "local government area",
    "sepal": "size of the leaf-like part under the petals",
    "petal": "size of the petals",
    "flipper": "size of the flipper",
    "spending": "how much or how readily they spend",
    "income": "money earned",
    "rating": "score given by a person",
    "fare": "price of the ticket",
}
OUTCOME_ORDER = [
    "survived",
    "churn",
    "churned",
    "attrition",
    "defaulted",
    "default",
    "fraud",
    "passed",
    "target",
    "outcome",
    "cgpa",
    "gpa",
    "profit",
    "revenue",
    "sales",
    "spending",
    "tip",
    "total",
    "mpg",
    "yield",
    "satisfaction",
    "rating",
    "score",
    "grade",
    "price",
    "salary",
    "amount",
    "value",
]


def singular(w: str) -> str:
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("sses", "shes", "ches", "xes")):
        return w[:-2]
    return w[:-1] if w.endswith("s") and not w.endswith("ss") else w


def plural(w: str) -> str:
    if w.endswith("y") and w[-2:-1] not in "aeiou":
        return w[:-1] + "ies"
    return w + ("es" if w.endswith(("s", "x", "ch", "sh")) else "s")


def main_outcome(profiles: dict[str, ColumnProfile]) -> str | None:
    """Pick the column most likely to be the target."""
    cands = [c for c, p in profiles.items() if p.kind in ("numeric", "boolean") and is_outcome(c)]
    rank = lambda c: min((OUTCOME_ORDER.index(t) for t in name_tokens(c) if t in OUTCOME_ORDER), default=99)
    return min(cands, key=rank) if cands else None


def _topic(profiles, summaries, file_name) -> tuple[str | None, str | None]:
    words = {singular(t) for c in profiles for t in name_tokens(c)}
    file_words = {singular(t) for t in name_tokens(Path(file_name).stem)}
    labels = set()
    for c in columns_of(profiles, "categorical"):
        s = summaries.get(c)
        if s and s["unique"] <= 20:
            labels |= {singular(t) for v in s["top_counts"].index for t in name_tokens(v)}
    scores = {}
    for topic, (_, keys) in TOPICS.items():
        keys = {singular(k) for k in keys.split()}
        hits = words & keys
        scores[topic] = len(hits) + 1.5 * len(file_words & keys) + 0.5 * min(2, len(labels & keys - hits))
    best = max(scores, key=scores.get)
    return (best, TOPICS[best][0]) if scores[best] >= 2 else (None, None)


def row_word(profiles, file_name: str, default: str | None) -> tuple[str | None, bool]:
    """Return (word for one row, confident)."""
    for c, p in profiles.items():
        if p.kind == "id":
            toks = [
                t
                for t in name_tokens(c)
                if t
                not in {
                    "id",
                    "no",
                    "number",
                    "code",
                    "uuid",
                    "key",
                    "index",
                    "ref",
                    "unnamed",
                    "row",
                    "serial",
                    "s",
                    "n",
                    "sn",
                }
            ]
            if toks and toks[0].isalpha() and len(toks[0]) > 2:
                return ROW_WORDS.get(toks[0], singular(toks[0])), True
    cols = {t for c in profiles for t in name_tokens(c)}  # tips.csv with a tip column is about bills, not tips
    toks = re.findall(r"[a-z]+", Path(file_name).stem.lower())
    for t in reversed(toks):
        if (
            len(t) > 3
            and t.endswith("s")
            and not t.endswith(("ss", "is", "us"))
            and t not in NOT_ROWS
            and singular(t) not in cols
        ):
            return singular(t), True
    return default, False


def join(items: list[str], limit: int = 5) -> str:
    items = [f"**{i}**" for i in items]
    if len(items) > limit:
        items = items[: limit - 1] + [f"{len(items) - limit + 1} more"]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def describe(profiles: dict[str, ColumnProfile], summaries: dict, rows: int, file_name: str) -> dict:
    """Build the intro text and column meanings."""
    topic, default = _topic(profiles, summaries, file_name)
    word, sure = row_word(profiles, file_name, default)
    noun = plural(word) if word and sure else "rows"
    parts = [
        f"This looks like data about **{topic}**."
        if topic
        else "The column names don't reveal a clear subject, so here is what the data holds."
    ]
    if word:
        parts.append(f"Each of the {rows:,} rows {'is' if sure else 'is probably'} one **{word}**.")
    else:
        parts.append(f"It has {rows:,} rows.")
    nums = [nice(c) for c in columns_of(profiles, "numeric")]
    cats = [nice(c) for c in columns_of(profiles, "categorical", "boolean")]
    texts, dates = [nice(c) for c in columns_of(profiles, "text")], columns_of(profiles, "datetime")
    if nums:
        parts.append(f"It measures {join(nums)}" + (f", and sorts them by {join(cats)}." if cats else "."))
    elif cats:
        parts.append(f"It sorts them by {join(cats)}.")
    if dates and summaries.get(dates[0]):
        d = summaries[dates[0]]
        parts.append(f"It covers {d['min']:%d %b %Y} to {d['max']:%d %b %Y}.")
    if texts:
        parts.append(f"It also has written answers in {join(texts)}.")
    goal = main_outcome(profiles)
    if goal:
        parts.append(
            f"The most useful question is probably what goes with {'a higher' if profiles[goal].kind == 'numeric' else 'a Yes for'} **{nice(goal)}**."
        )
    return {
        "text": " ".join(parts),
        "noun": noun,
        "known": topic is not None,
        "columns": explain_columns(profiles, summaries),
    }


def explain_columns(profiles, summaries) -> list[dict]:
    out = []
    for c, p in profiles.items():
        s = summaries.get(c)
        meaning = next((GLOSSARY[t] for t in name_tokens(c) if t in GLOSSARY), "")
        if p.kind == "numeric" and s:
            holds = f"Numbers, usually {an.fmt_num(s['q1'], p)} to {an.fmt_num(s['q3'], p)}"
        elif p.kind == "categorical" and s:
            top = [str(v) for v in s["top_counts"].index[:4]]
            holds = f"{s['unique']} groups: {', '.join(top)}" + (" and more" if s["unique"] > 4 else "")
        elif p.kind == "boolean" and s:
            holds = f"Yes or No ({s['yes_pct']:.0f}% Yes)"
        elif p.kind == "datetime" and s:
            holds = f"Dates covering {an.describe_span(s['span_days'])}"
        else:
            holds = {
                "text": "Written answers",
                "id": "A code that identifies each row",
                "constant": "The same value in every row",
                "empty": "Nothing",
            }.get(p.kind, "")
        out.append({"Column": c, "Meaning": meaning.capitalize(), "What it holds": holds})
    return out
