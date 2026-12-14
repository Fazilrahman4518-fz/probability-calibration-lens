"""CLI for Probability Calibration Lens."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import DataValidationError, calibration_report, load_predictions, report_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit probability calibration for a binary classifier.")
    parser.add_argument("--data", required=True, help="CSV containing probability and actual columns")
    parser.add_argument("--probability-column", default="probability")
    parser.add_argument("--actual-column", default="actual")
    parser.add_argument("--bins", type=int, default=10, help="Equal-width reliability bins (default: 10)")
    parser.add_argument("--output", help="Optional JSON output path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        predictions = load_predictions(args.data, args.probability_column, args.actual_column)
        rendered = report_json(calibration_report(predictions, args.bins))
        if args.output:
            Path(args.output).write_text(rendered, encoding="utf-8")
        print(rendered, end="")
        return 0
    except DataValidationError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
