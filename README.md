# SpendSense

**Intelligent expense analytics for individuals and small businesses.**

SpendSense turns a bank-export CSV into categorized transactions, monthly cash-flow summaries, recurring-payment candidates and reviewable unusual-spending flags. It runs locally: your transaction data stays on your machine, and no API key is required.

## Features

- **Automated transaction categorization:** a TF-IDF + logistic-regression text classifier predicts categories and returns a confidence score.
- **Unusual-spending review:** a robust median/MAD threshold flags unusually large expenses and explains the threshold used. These flags are prompts for human review, not fraud claims.
- **Recurring-payment candidates:** repeated expense descriptions are surfaced for review; repetition alone does not prove a subscription.
- **Monthly cash-flow reports:** calculates income, spending and net cash flow per month.
- **CSV import and export:** reads a simple transaction CSV and writes three analysis reports.
- **Local-first privacy:** processing happens on your machine; transactions are not sent to an external AI service.

## Requirements

- Python 3.10+
- pip

## Quick start

```bash
git clone https://github.com/KcDanielDev/Spendsense.git
cd Spendsense
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
spendsense data/sample_transactions.csv
```

The command creates three reports in the current directory:

- `spendsense_report_transactions.csv`
- `spendsense_report_recurring.csv`
- `spendsense_report_monthly.csv`

Choose a different output prefix:

```bash
spendsense path/to/transactions.csv --output reports/march
```

## Input format

CSV files must contain these columns:

| Column | Meaning |
|---|---|
| `date` | Transaction date parseable by pandas |
| `description` | Merchant or transaction description |
| `amount` | Signed amount: positive = income, negative = spending |

Example:

```csv
date,description,amount
2026-03-01,Salary,250000
2026-03-02,Groceries,-18000
```

Zero amounts, missing values and invalid dates are rejected with a clear error. Additional columns are retained.

## How the machine-learning component works

The categorizer is a supervised text-classification baseline: TF-IDF converts transaction descriptions into text features, and logistic regression predicts one of the categories represented by the bundled seed examples. The seed examples are intentionally small so the application works out of the box. For meaningful use, replace or extend `SEED_EXAMPLES` with reviewed, representative, locally labeled transactions and evaluate precision and recall per category. A confidence score is a model score, not a guarantee of correctness.

The unusual-spending detector is a transparent statistical heuristic, not a trained fraud-detection model. It uses the median and median absolute deviation of outflows. Small datasets may not provide enough evidence to flag unusual spending.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

GitHub Actions runs the test suite and Ruff on pushes and pull requests.

## Privacy and responsible use

- Experiment with exported, non-sensitive sample data.
- The tool processes files locally and does not send transactions to a third-party API.
- Review categories and unusual-spending flags manually.
- Do not use this tool as the sole basis for financial, lending, fraud or compliance decisions.
- This project is an educational decision-support tool, not financial advice or accounting software.

## Roadmap

- User-labeled training data and per-category evaluation reports.
- Merchant normalization and stronger recurring-payment matching.
- Optional dashboard for filtering and reviewing predictions.
- Multi-currency support with explicit exchange-rate provenance.

## License

MIT. See [LICENSE](LICENSE).
