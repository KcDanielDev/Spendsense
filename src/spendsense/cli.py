"""Command-line interface for SpendSense."""

from __future__ import annotations

import argparse
from pathlib import Path

from .analyzer import analyze_file


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="spendsense", description="Categorize transactions and uncover cash-flow patterns."
    )
    parser.add_argument(
        "csv", type=Path, help="CSV file with date, description and signed amount columns"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("spendsense_report"), help="Output filename prefix"
    )
    args = parser.parse_args()

    try:
        transactions, recurring, summary = analyze_file(args.csv)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    transactions.to_csv(args.output.with_name(args.output.name + "_transactions.csv"), index=False)
    recurring.to_csv(args.output.with_name(args.output.name + "_recurring.csv"), index=False)
    summary.to_csv(args.output.with_name(args.output.name + "_monthly.csv"), index=False)

    print("\nMONTHLY CASH FLOW")
    print(summary.to_string(index=False) if not summary.empty else "No transactions found.")
    print("\nUNUSUAL OUTFLOWS")
    unusual = transactions[transactions["unusual"]]
    if unusual.empty:
        print("No unusual outflows flagged.")
    else:
        print(unusual[["date", "description", "amount", "anomaly_reason"]].to_string(index=False))
    print(f"\nReports saved with prefix: {args.output}")


if __name__ == "__main__":
    main()
