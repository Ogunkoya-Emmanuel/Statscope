"""Read supported file types into a DataFrame."""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from dataclasses import dataclass, field

import pandas as pd

SUPPORTED_FORMATS = {
    "csv": "CSV",
    "tsv": "Tab-separated (TSV)",
    "txt": "Text table",
    "xlsx": "Excel",
    "xls": "Excel 97-2003",
    "xlsm": "Excel (macro-enabled)",
    "ods": "OpenDocument spreadsheet",
    "json": "JSON",
    "jsonl": "JSON Lines",
    "parquet": "Parquet",
    "sav": "SPSS",
    "dta": "Stata",
    "sas7bdat": "SAS",
}

EXCEL_EXTENSIONS = {"xlsx", "xls", "xlsm", "ods"}
ENCODINGS = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]


class LoadError(Exception):
    pass


@dataclass
class LoadResult:
    df: pd.DataFrame
    file_type: str
    notes: list[str] = field(default_factory=list)


def get_extension(file_name: str) -> str:
    return file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""


def list_sheets(data: bytes, file_name: str) -> list[str]:
    if get_extension(file_name) not in EXCEL_EXTENSIONS:
        return []
    try:
        return [str(s) for s in pd.ExcelFile(io.BytesIO(data)).sheet_names]
    except Exception:
        return []


def load_file(data: bytes, file_name: str, sheet: str | None = None) -> LoadResult:
    """Load a file, raising LoadError with a readable message."""
    ext = get_extension(file_name)
    if ext not in SUPPORTED_FORMATS:
        raise LoadError(
            f"'.{ext}' files are not supported yet. Supported: {', '.join('.' + e for e in SUPPORTED_FORMATS)}"
        )
    if not data:
        raise LoadError("The file is empty.")

    notes: list[str] = []
    try:
        if ext in {"csv", "tsv", "txt"}:
            df = _read_delimited(data, ext, notes)
        elif ext in EXCEL_EXTENSIONS:
            df = _read_excel(data, sheet, notes)
        elif ext in {"json", "jsonl"}:
            df = _read_json(data, ext, notes)
        elif ext == "parquet":
            df = pd.read_parquet(io.BytesIO(data))
        elif ext == "sav":
            df = _read_spss(data, notes)
        elif ext == "dta":
            df = pd.read_stata(io.BytesIO(data))
        elif ext == "sas7bdat":
            df = pd.read_sas(io.BytesIO(data), format="sas7bdat", encoding="latin-1")
        else:
            raise LoadError(f"Unsupported format: .{ext}")
    except LoadError:
        raise
    except ImportError as e:
        raise LoadError(f"A library needed for .{ext} files is missing: {e}") from e
    except Exception as e:
        raise LoadError(
            f"Could not read this {SUPPORTED_FORMATS[ext]} file. "
            f"It may be damaged or not really a .{ext} file. (Details: {e})"
        ) from e

    df = _tidy(df, notes)
    if df.empty or df.shape[1] == 0:
        raise LoadError("The file was read, but it contains no data rows.")
    return LoadResult(df=df, file_type=SUPPORTED_FORMATS[ext], notes=notes)


def _decode(data: bytes, notes: list[str]) -> str:
    for enc in ENCODINGS:
        try:
            text = data.decode(enc)
            if enc in {"cp1252", "latin-1"}:
                notes.append(f"File was not UTF-8; read it using {enc} encoding.")
            return text
        except UnicodeDecodeError:
            continue
    raise LoadError("Could not work out the text encoding of this file.")


def _read_delimited(data: bytes, ext: str, notes: list[str]) -> pd.DataFrame:
    text = _decode(data, notes)
    sample = text[:20000]
    if ext == "tsv":
        sep = "\t"
    else:
        try:
            sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            sep = ","
        if sep != ",":
            names = {"\t": "tabs", ";": "semicolons", "|": "pipes (|)"}
            notes.append(f"Detected that columns are separated by {names.get(sep, sep)}.")
    try:
        return pd.read_csv(io.StringIO(text), sep=sep, skipinitialspace=True)
    except pd.errors.ParserError:
        notes.append("Some rows had the wrong number of columns and were skipped.")
        return pd.read_csv(io.StringIO(text), sep=sep, skipinitialspace=True, on_bad_lines="skip", engine="python")
    except pd.errors.EmptyDataError as e:
        raise LoadError("The file is empty.") from e


def _read_excel(data: bytes, sheet: str | None, notes: list[str]) -> pd.DataFrame:
    xls = pd.ExcelFile(io.BytesIO(data))
    sheets = [str(s) for s in xls.sheet_names]
    chosen = sheet if sheet in sheets else sheets[0]
    if len(sheets) > 1:
        notes.append(f"This workbook has {len(sheets)} sheets; showing '{chosen}'.")
    df = xls.parse(chosen)
    # the real header may sit below a title row
    if df.shape[1] and df.columns.astype(str).str.startswith("Unnamed").mean() > 0.5:
        raw = xls.parse(chosen, header=None)
        header_row = raw.notna().sum(axis=1).idxmax()
        df = xls.parse(chosen, header=int(header_row))
        notes.append(f"Found the column headers on row {int(header_row) + 1}.")
    return df


def _read_json(data: bytes, ext: str, notes: list[str]) -> pd.DataFrame:
    text = _decode(data, notes)
    if ext == "jsonl":
        return pd.read_json(io.StringIO(text), lines=True)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return pd.read_json(io.StringIO(text), lines=True)
    if isinstance(obj, dict):
        list_keys = [k for k, v in obj.items() if isinstance(v, list) and v and isinstance(v[0], dict)]
        if list_keys:
            notes.append(f"Used the records inside the '{list_keys[0]}' key.")
            obj = obj[list_keys[0]]
        else:
            obj = [obj]
    df = pd.json_normalize(obj)
    if any("." in str(c) for c in df.columns):
        notes.append("Nested JSON fields were flattened (e.g. 'address.city').")
    return df


def _read_spss(data: bytes, notes: list[str]) -> pd.DataFrame:
    # pyreadstat only reads from a path
    with tempfile.NamedTemporaryFile(suffix=".sav", delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        import pyreadstat

        df, meta = pyreadstat.read_sav(path, apply_value_formats=True)
        if meta.variable_value_labels:
            notes.append("SPSS value labels were applied (codes shown as their labels).")
        return df
    finally:
        os.unlink(path)


def _tidy(df: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    """Drop empty rows and columns, and make names unique."""
    before = df.shape
    df = df.dropna(how="all").dropna(axis=1, how="all")
    removed_rows, removed_cols = before[0] - df.shape[0], before[1] - df.shape[1]
    if removed_rows:
        notes.append(f"Removed {removed_rows} completely empty row(s).")
    if removed_cols:
        notes.append(f"Removed {removed_cols} completely empty column(s).")

    names, seen = [], {}
    for i, col in enumerate(df.columns):
        name = str(col).strip() or f"column_{i + 1}"
        if name.startswith("Unnamed:"):
            name = f"column_{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        names.append(name)
    df.columns = names
    return df.reset_index(drop=True)
