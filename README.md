# 📊 Statscope

Upload a dataset and see what it says, how strong the evidence is, and what could mislead you.

**Live app:** https://statscope-new-himanwellxxxgnvs.streamlit.app

## Features

- Describes what a dataset is about and what each column means
- Ranks the main findings, each with a chart and an evidence rating
- Finds links, trends, customer-style groups, curved patterns and unusual values
- Answers typed questions such as "Which age group spends more?"
- Checks for missing values, inconsistent spellings and wrong column types
- Exports a PDF report and a cleaned CSV
- Reads CSV, Excel, ODS, JSON, Parquet, SPSS, Stata and SAS files

## Run locally

Needs Python 3.12 or newer.

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m streamlit run app.py
```

On Mac or Linux, activate with `source venv/bin/activate`.

## Gemini (optional)

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add a key from [Google AI Studio](https://aistudio.google.com).

Python does all the calculations. Gemini explains the results, and its text is dropped if it contains a number the app didn't calculate. Rows, comments and ID values are not sent.

## Methods

Spearman or Pearson correlation, Kruskal-Wallis, chi-square and k-means, with a Benjamini-Hochberg correction for multiple tests.

## Tests

```bash
pip install pytest
python -m pytest
```
