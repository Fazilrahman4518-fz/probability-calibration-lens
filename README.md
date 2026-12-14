# Probability Calibration Lens

A dependency-free Python CLI for auditing whether binary-classifier probabilities match observed outcomes.

A classifier can rank examples well while still producing probabilities that are too confident or too cautious. Probability Calibration Lens turns prediction rows into an auditable calibration report with Brier score, log loss, expected calibration error (ECE), maximum calibration error, and reliability bins.

## Why it is useful

- Evaluates probability quality separately from ranking or accuracy.
- Uses only the Python standard library, making it easy to run in CI.
- Emits stable JSON suitable for model evaluation pipelines.
- Includes reliability-bin details for diagnosing overconfidence and underconfidence.
- Validates probabilities and labels before calculating metrics.

This project evaluates **calibration**, not fairness, input drift, or model ranking quality. The metrics should be interpreted with sample size, class balance, and the decision cost of errors.

## Quick start

Python 3.10+ is recommended.

```bash
python -m venv .venv
. .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python -m calibration_lens.cli \
  --data examples/predictions.csv \
  --bins 10 \
  --output report.json
```

The input CSV must contain `probability` and `actual` columns. `probability` must be in `[0, 1]`; `actual` must be `0` or `1`.

## Metrics

- **Brier score:** Mean squared error between predicted probability and binary outcome. Lower is better.
- **Log loss:** Penalizes confident incorrect predictions more heavily. Lower is better.
- **Expected calibration error:** A sample-weighted average of the absolute gap between mean predicted probability and observed positive rate across equal-width bins. Lower is better.
- **Maximum calibration error:** The largest absolute bin-level calibration gap.

The reliability bins include boundaries, sample count, mean probability, observed rate, and absolute gap. Empty bins remain in the report so charts and downstream consumers retain stable bin positions.

## CLI options

| Option | Description |
|---|---|
| `--data` | Prediction CSV path. |
| `--probability-column` | Probability column name (default: `probability`). |
| `--actual-column` | Ground-truth column name (default: `actual`). |
| `--bins` | Number of equal-width bins (default: `10`). |
| `--output` | Optional JSON report path; the report is also printed to stdout. |

## Development

```bash
python -m unittest discover -s tests -v
python -m calibration_lens.cli --data examples/predictions.csv
```

## Limitations

- Metrics are for binary classification only.
- ECE depends on the chosen number of bins and can hide within-bin variation.
- No confidence intervals are calculated.
- Calibration does not imply fairness or good ranking performance.
- Tiny or highly imbalanced evaluation sets can produce unstable estimates.

## License

MIT. See [LICENSE](LICENSE).
