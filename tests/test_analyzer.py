from pathlib import Path

import pandas as pd
import pytest

from spendsense.analyzer import (
    categorize_transactions,
    detect_unusual_spending,
    load_transactions,
    monthly_summary,
    recurring_merchants,
)

DATA = Path(__file__).parents[1] / "data" / "sample_transactions.csv"


def test_sample_file_loads_and_sorts():
    frame = load_transactions(DATA)
    assert len(frame) == 19
    assert frame["date"].is_monotonic_increasing


def test_missing_required_column_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("date,description\n2026-01-01,Groceries\n", encoding="utf-8")
    with pytest.raises(ValueError, match="amount"):
        load_transactions(path)


def test_categorizer_adds_category_and_confidence():
    frame = pd.DataFrame({"description": ["Uber taxi ride", "monthly salary"]})
    result = categorize_transactions(frame)
    assert result["category"].tolist() == ["Transport", "Income"]
    assert result["category_confidence"].between(0, 1).all()


def test_anomaly_detector_flags_large_outflow():
    frame = pd.DataFrame({"amount": [-10, -11, -9, -10, -1000]})
    result = detect_unusual_spending(frame)
    assert result.iloc[-1]["unusual"]
    assert "threshold" in result.iloc[-1]["anomaly_reason"]


def test_monthly_summary_calculates_net_cash_flow():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "amount": [100, -35],
        }
    )
    result = monthly_summary(frame).iloc[0]
    assert result["income"] == 100
    assert result["spending"] == 35
    assert result["net_cash_flow"] == 65


def test_recurring_merchants_detect_repeated_descriptions():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-02-02"]),
            "description": ["Internet plan", "Internet plan", "Taxi"],
            "amount": [-100, -100, -20],
        }
    )
    result = recurring_merchants(frame)
    assert result.iloc[0]["description"] == "internet plan"
    assert result.iloc[0]["occurrences"] == 2
