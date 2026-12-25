"""Column type detection and conversion."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

KINDS = ["numeric", "categorical", "boolean", "datetime", "text", "id", "constant", "empty"]

KIND_LABELS = {
    "numeric": "Number",
    "categorical": "Category",
    "boolean": "Yes / No",
    "datetime": "Date / time",
    "text": "Free text",
    "id": "Identifier",
    "constant": "Single value",
    "empty": "Empty",
}

NA_TOKENS = {"", "na", "n/a", "nan", "null", "none", "nil", "-", "--", "?", "missing", "#n/a"}

TRUE_TOKENS = {"true", "yes", "y", "t"}
FALSE_TOKENS = {"false", "no", "n", "f"}

# always treated as an identifier
ID_NAME_TOKENS = {"id", "uuid", "guid", "index", "idx", "key", "serial", "sn", "code", "no", "matric", "ref"}
# identifier only if values are nearly all unique
WEAK_ID_TOKENS = {"number", "num", "phone", "tel", "account", "reference", "reg"}

CURRENCY_CHARS = r"[₦$€£¥₹,\s]"


@dataclass
class ColumnProfile:
    name: str
    kind: str
    original_dtype: str
    notes: list[str] = field(default_factory=list)
    is_percent: bool = False
    is_currency: bool = False
    currency_symbol: str = ""
    unparsed_examples: list[str] = field(default_factory=list)


def name_tokens(name: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return [t.lower() for t in re.split(r"[^A-Za-z0-9]+", spaced) if t]


def has_id_name(name: str, include_weak: bool = False) -> bool:
    tokens = set(name_tokens(name))
    if str(name).strip().lower() in {"#", "s/n"}:
        return True
    return bool(tokens & ID_NAME_TOKENS) or (include_weak and bool(tokens & WEAK_ID_TOKENS))


def is_text_dtype(s: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def clean_text_values(s: pd.Series) -> pd.Series:
    out = s.astype("object").where(s.notna(), None)
    out = out.map(lambda v: v.strip() if isinstance(v, str) else v)
    return out.map(lambda v: np.nan if isinstance(v, str) and v.lower() in NA_TOKENS else v)


def to_numeric_smart(s: pd.Series) -> tuple[pd.Series, dict]:
    """Parse currency, percentages, (300) and 1.2k style values."""
    info = {
        "percent": False,
        "currency": "",
    }
    text = s.dropna().astype(str)
    if len(text):
        if text.str.contains("%", regex=False).mean() > 0.5:
            info["percent"] = True
        for sym in "₦$€£¥₹":
            if text.str.contains(sym, regex=False).mean() > 0.5:
                info["currency"] = sym
                break
        if text.str.upper().str.contains(r"\bNGN\b|\bN\s?\d", regex=True).mean() > 0.5 and not info["currency"]:
            info["currency"] = "₦"

    def convert(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        if isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
            return float(v)
        t = str(v).strip()
        neg = t.startswith("(") and t.endswith(")")
        t = t.strip("()")
        t = re.sub(r"(?i)^(ngn|usd|n)(?=\s?[\d.])", "", t)
        t = re.sub(CURRENCY_CHARS, "", t).replace("%", "")
        mult = 1
        m = re.fullmatch(r"(-?\d*\.?\d+)([kKmMbB])", t)
        if m:
            t, mult = m.group(1), {"k": 1e3, "m": 1e6, "b": 1e9}[m.group(2).lower()]
        try:
            val = float(t) * mult
        except ValueError:
            return np.nan
        return -val if neg else val

    return s.map(convert).astype("float64"), info


def to_datetime_smart(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=_prefers_dayfirst(s))
        except (TypeError, ValueError):
            return pd.to_datetime(s, errors="coerce")


def _prefers_dayfirst(s: pd.Series) -> bool:
    # 25/12/2024 is the usual style in Nigeria
    sample = s.dropna().astype(str).head(200)
    parts = sample.str.extract(r"^(\d{1,2})[/\-.](\d{1,2})[/\-.]\d{2,4}")
    if parts.isna().all().all():
        return False
    first = pd.to_numeric(parts[0], errors="coerce")
    second = pd.to_numeric(parts[1], errors="coerce")
    return bool((first > 12).any() or not (second > 12).any())


def _looks_like_dates(text: pd.Series) -> bool:
    # so "Mon" or "12" never count as dates
    sample = text.head(500).astype(str)
    return sample.str.contains(r"\d{1,4}[-/.:]\d{1,2}|\d{4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}").mean() > 0.9


def _to_boolean(s: pd.Series) -> pd.Series:
    def conv(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return pd.NA
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        t = str(v).strip().lower()
        if t in TRUE_TOKENS or t in {"1", "1.0"}:
            return True
        if t in FALSE_TOKENS or t in {"0", "0.0"}:
            return False
        return pd.NA

    return s.map(conv).astype("boolean")


def detect_column(name: str, s: pd.Series) -> tuple[ColumnProfile, pd.Series]:
    """Return a column profile and the converted column."""
    prof = ColumnProfile(name=name, kind="categorical", original_dtype=str(s.dtype))
    raw = s

    if is_text_dtype(s):
        s = clean_text_values(s)
        n_tokens = int(raw.notna().sum() - s.notna().sum())
        if n_tokens:
            prof.notes.append(f"{n_tokens} value(s) like 'N/A' or '-' were treated as missing.")

    non_null = s.dropna()
    n = len(non_null)
    if n == 0:
        prof.kind = "empty"
        return prof, s
    nunique = non_null.nunique()
    if nunique == 1:
        prof.kind = "constant"
        return prof, s

    if pd.api.types.is_bool_dtype(s):
        prof.kind = "boolean"
        return prof, s.astype("boolean")
    if pd.api.types.is_datetime64_any_dtype(s):
        prof.kind = "datetime"
        return prof, s
    if pd.api.types.is_numeric_dtype(s):
        return _classify_numeric(prof, s.astype("float64"), name)

    text = non_null.astype(str)
    lowered = set(text.str.lower().unique())

    if nunique == 2 and lowered <= (TRUE_TOKENS | FALSE_TOKENS | {"1", "0"}):
        prof.kind = "boolean"
        return prof, _to_boolean(s)

    numeric, info = to_numeric_smart(s)
    ok = numeric.notna().sum() / n
    if ok >= 0.9:
        prof.is_percent = info["percent"]
        prof.currency_symbol = info["currency"]
        prof.is_currency = bool(info["currency"])
        if info["currency"]:
            prof.notes.append(f"Money values ({info['currency']}) were converted to numbers.")
        elif info["percent"]:
            prof.notes.append("Percentages were converted to numbers (45% → 45).")
        elif not pd.api.types.is_numeric_dtype(raw):
            prof.notes.append("Numbers stored as text were converted (e.g. '1,200' → 1200).")
        if ok < 1:
            bad = text[numeric.loc[text.index].isna()].unique()[:5]
            prof.unparsed_examples = [str(b) for b in bad]
            prof.notes.append(
                f"{n - numeric.notna().sum()} value(s) could not be read as numbers "
                f"(e.g. {', '.join(repr(b) for b in prof.unparsed_examples[:3])}) and were set to missing."
            )
        prof2, conv = _classify_numeric(prof, numeric, name)
        return prof2, conv

    if _looks_like_dates(text):
        dates = to_datetime_smart(s)
        if dates.notna().sum() / n >= 0.9:
            prof.kind = "datetime"
            return prof, dates

    avg_words = text.str.split().str.len().mean()
    unique_ratio = nunique / n

    if has_id_name(name, include_weak=True) and unique_ratio > 0.9:
        prof.kind = "id"
        return prof, s
    if unique_ratio > 0.95 and avg_words <= 1.5 and n >= 20:
        prof.kind = "id"
        prof.notes.append("Almost every value is different, so this looks like a code or identifier.")
        return prof, s
    if avg_words >= 4 or (unique_ratio > 0.6 and text.str.len().mean() > 25):
        prof.kind = "text"
        return prof, s

    prof.kind = "categorical"
    if nunique > 50:
        prof.notes.append(f"Has {nunique} different values - only the most common are shown.")
    return prof, s


def _classify_numeric(prof: ColumnProfile, s: pd.Series, name: str):
    non_null = s.dropna()
    n, nunique = len(non_null), non_null.nunique()
    is_integer = bool(np.all(np.isclose(non_null, np.round(non_null))))

    if nunique == 2 and set(non_null.unique()) <= {0.0, 1.0} and not prof.is_currency:
        prof.kind = "boolean"
        prof.notes.append("Only 0 and 1 appear, so this is treated as Yes (1) / No (0).")
        return prof, s.map(lambda v: pd.NA if pd.isna(v) else bool(v)).astype("boolean")

    if is_integer and has_id_name(name, include_weak=True) and nunique / n > 0.9:
        prof.kind = "id"
        return prof, s
    if is_integer and has_id_name(name):
        prof.kind = "categorical"
        prof.notes.append("Looks like a code for groups (e.g. store number), so it is treated as a category.")
        return prof, s.map(lambda v: v if pd.isna(v) else str(int(v))).astype("object")
    digits = non_null.abs().astype("int64").astype(str).str.len() if is_integer else None
    if (
        is_integer
        and not prof.is_currency
        and nunique == n
        and n >= 10
        and non_null.min() >= 1e5
        and digits.nunique() == 1
    ):
        prof.kind = "id"
        prof.notes.append(
            "Every value is a different long number of the same length, so this looks like a code (e.g. matric or phone number)."
        )
        return prof, s
    if is_integer and nunique == n and n >= 10 and (non_null.max() - non_null.min() + 1) == n:
        prof.kind = "id"
        prof.notes.append("Values run 1, 2, 3, … with no repeats, so this looks like a row number.")
        return prof, s

    prof.kind = "numeric"
    return prof, s


def convert_as(s: pd.Series, kind: str) -> pd.Series:
    """Apply a type chosen by the user."""
    cleaned = clean_text_values(s) if is_text_dtype(s) else s
    if kind == "numeric":
        return cleaned if pd.api.types.is_numeric_dtype(cleaned) else to_numeric_smart(cleaned)[0]
    if kind == "datetime":
        return to_datetime_smart(cleaned)
    if kind == "boolean":
        return _to_boolean(cleaned)
    if kind in {"categorical", "text", "id"}:
        return cleaned.map(lambda v: v if pd.isna(v) else str(v)).astype("object")
    return cleaned


def prepare(df: pd.DataFrame, overrides: dict[str, str] | None = None):
    overrides = overrides or {}
    out, profiles = {}, {}
    for col in df.columns:
        prof, conv = detect_column(col, df[col])
        if col in overrides and overrides[col] != prof.kind:
            conv = convert_as(df[col], overrides[col])
            prof.notes.append(
                f"You changed this column's type from {KIND_LABELS[prof.kind]} to {KIND_LABELS[overrides[col]]}."
            )
            prof.kind = overrides[col]
        out[col], profiles[col] = conv, prof
    return pd.DataFrame(out, index=df.index), profiles


def columns_of(profiles: dict[str, ColumnProfile], *kinds: str) -> list[str]:
    return [c for c, p in profiles.items() if p.kind in kinds]
