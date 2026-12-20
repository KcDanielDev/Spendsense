"""Core transaction analysis functionality."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

REQUIRED_COLUMNS = {"date", "description", "amount"}
SEED_EXAMPLES = [
    ("supermarket groceries food market", "Groceries"),
    ("restaurant cafe takeaway food", "Dining"),
    ("uber bolt taxi bus transport fuel", "Transport"),
    ("electricity water internet airtime data", "Utilities"),
    ("salary wages freelance payment", "Income"),
    ("pharmacy hospital clinic medicine", "Healthcare"),
    ("movie cinema games streaming subscription", "Entertainment"),
    ("rent landlord housing apartment", "Housing"),
    ("school tuition books course", "Education"),
    ("clothing shoes fashion shopping", "Shopping"),
    ("bank transfer savings investment", "Financial"),
]


def load_transactions(path: str | Path) -> pd.DataFrame:
    """Load and validate a CSV with date, description and signed amount columns.

    Positive amounts represent money received; negative amounts represent spending.
    """
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing required column(s): {', '.join(sorted(missing))}")
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce")
    frame["description"] = frame["description"].fillna("").astype(str).str.strip()
    invalid = frame["date"].isna() | frame["amount"].isna() | frame["description"].eq("")
    if invalid.any():
        raise ValueError(
            f"CSV contains {int(invalid.sum())} invalid row(s); "
            "check date, amount and description."
        )
    if (frame["amount"] == 0).any():
        raise ValueError("Transaction amounts cannot be zero.")
    return frame.sort_values("date").reset_index(drop=True)


def _clean_description(value: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", str(value).lower()).strip()


def categorize_transactions(frame: pd.DataFrame) -> pd.DataFrame:
    """Predict categories from transaction descriptions with a small text classifier.

    The included seed examples make the model usable immediately. This is a baseline,
    not a substitute for validating predictions against a user's own labeled data.
    """
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    texts, labels = zip(*SEED_EXAMPLES)
    model.fit([_clean_description(text) for text in texts], labels)
    result = frame.copy()
    cleaned = result["description"].map(_clean_description)
    result["category"] = model.predict(cleaned)
    probabilities = model.predict_proba(cleaned)
    result["category_confidence"] = probabilities.max(axis=1).round(3)
    return result


def detect_unusual_spending(frame: pd.DataFrame) -> pd.DataFrame:
    """Flag unusually large outflows using a robust median/MAD threshold.

    This deterministic method exposes its threshold, making flags easier to explain
    than opaque anomaly scores.
    """
    result = frame.copy()
    expenses = result["amount"].where(result["amount"] < 0).abs().dropna()
    result["unusual"] = False
    result["anomaly_reason"] = ""
    if len(expenses) < 4:
        return result
    median = float(expenses.median())
    mad = float((expenses - median).abs().median())
    threshold = median + (3.5 * 1.4826 * mad if mad else max(median, 1.0) * 2)
    mask = (result["amount"] < 0) & (result["amount"].abs() > threshold)
    result.loc[mask, "unusual"] = True
    result.loc[mask, "anomaly_reason"] = (
        "Outflow exceeds the robust spending threshold "
        f"({threshold:.2f}); review to confirm whether it is expected."
    )
    return result


def recurring_merchants(frame: pd.DataFrame, minimum_occurrences: int = 2) -> pd.DataFrame:
    """Identify repeated description labels; this is a review aid, not proof of a bill."""
    expenses = frame[frame["amount"] < 0].copy()
    if expenses.empty:
        return pd.DataFrame(
            columns=["description", "occurrences", "average_amount", "first_seen", "last_seen"]
        )
    grouped = expenses.groupby(expenses["description"].str.lower()).agg(
        occurrences=("description", "size"),
        average_amount=("amount", lambda values: round(float(values.abs().mean()), 2)),
        first_seen=("date", "min"),
        last_seen=("date", "max"),
    )
    grouped.index.name = "description"
    return grouped[grouped["occurrences"] >= minimum_occurrences].reset_index().sort_values(
        ["occurrences", "description"], ascending=[False, True]
    )


def monthly_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Return monthly income, spending and net cash flow."""
    work = frame.copy()
    work["month"] = work["date"].dt.to_period("M").astype(str)
    work["income"] = work["amount"].clip(lower=0)
    work["spending"] = -work["amount"].clip(upper=0)
    summary = work.groupby("month", as_index=False).agg(
        income=("income", "sum"), spending=("spending", "sum")
    )
    summary["net_cash_flow"] = summary["income"] - summary["spending"]
    return summary.round({"income": 2, "spending": 2, "net_cash_flow": 2})


def analyze_file(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run categorization and anomaly checks, plus recurring-payment analysis."""
    transactions = load_transactions(path)
    enriched = detect_unusual_spending(categorize_transactions(transactions))
    recurring = recurring_merchants(enriched)
    summary = monthly_summary(enriched)
    return enriched, recurring, summary
