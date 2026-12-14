"""Probability calibration metrics for binary classifiers."""
from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


class DataValidationError(ValueError):
    """Raised when prediction data is invalid or incomplete."""


def load_predictions(path: str | Path, probability_column: str = "probability", actual_column: str = "actual") -> list[tuple[float, int]]:
    file_path = Path(path)
    if not file_path.exists():
        raise DataValidationError(f"prediction file does not exist: {file_path}")
    with file_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or probability_column not in reader.fieldnames or actual_column not in reader.fieldnames:
            raise DataValidationError(f"CSV must contain '{probability_column}' and '{actual_column}' columns")
        rows: list[tuple[float, int]] = []
        for line_number, row in enumerate(reader, start=2):
            try:
                probability = float((row[probability_column] or "").strip())
                actual = int((row[actual_column] or "").strip())
            except (TypeError, ValueError) as error:
                raise DataValidationError(f"invalid value on CSV line {line_number}") from error
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise DataValidationError(f"probability on CSV line {line_number} must be between 0 and 1")
            if actual not in (0, 1):
                raise DataValidationError(f"actual on CSV line {line_number} must be 0 or 1")
            rows.append((probability, actual))
    if not rows:
        raise DataValidationError("prediction CSV has no data rows")
    return rows


@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_probability: float | None
    observed_rate: float | None
    absolute_gap: float | None


def reliability_bins(predictions: list[tuple[float, int]], bins: int = 10) -> list[ReliabilityBin]:
    if bins < 2:
        raise DataValidationError("bins must be at least 2")
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(bins)]
    for probability, actual in predictions:
        index = min(bins - 1, int(probability * bins))
        buckets[index].append((probability, actual))
    result: list[ReliabilityBin] = []
    for index, bucket in enumerate(buckets):
        lower, upper = index / bins, (index + 1) / bins
        if not bucket:
            result.append(ReliabilityBin(lower, upper, 0, None, None, None))
            continue
        mean_probability = sum(probability for probability, _ in bucket) / len(bucket)
        observed_rate = sum(actual for _, actual in bucket) / len(bucket)
        result.append(ReliabilityBin(lower, upper, len(bucket), round(mean_probability, 8), round(observed_rate, 8), round(abs(mean_probability - observed_rate), 8)))
    return result


def brier_score(predictions: list[tuple[float, int]]) -> float:
    _require_predictions(predictions)
    return sum((probability - actual) ** 2 for probability, actual in predictions) / len(predictions)


def log_loss(predictions: list[tuple[float, int]], epsilon: float = 1e-15) -> float:
    _require_predictions(predictions)
    total = 0.0
    for probability, actual in predictions:
        clipped = min(1 - epsilon, max(epsilon, probability))
        total -= actual * math.log(clipped) + (1 - actual) * math.log(1 - clipped)
    return total / len(predictions)


def _require_predictions(predictions: list[tuple[float, int]]) -> None:
    if not predictions:
        raise DataValidationError("at least one prediction is required")


def calibration_report(predictions: list[tuple[float, int]], bins: int = 10) -> dict:
    _require_predictions(predictions)
    buckets = reliability_bins(predictions, bins)
    populated = [bucket for bucket in buckets if bucket.count]
    ece = sum(bucket.count * (bucket.absolute_gap or 0.0) for bucket in populated) / len(predictions)
    max_gap = max((bucket.absolute_gap or 0.0 for bucket in populated), default=0.0)
    return {
        "summary": {
            "samples": len(predictions),
            "bins": bins,
            "brier_score": round(brier_score(predictions), 8),
            "log_loss": round(log_loss(predictions), 8),
            "expected_calibration_error": round(ece, 8),
            "maximum_calibration_error": round(max_gap, 8),
        },
        "reliability_bins": [asdict(bucket) for bucket in buckets],
    }


def report_json(report: dict) -> str:
    return json.dumps(report, indent=2) + "\n"
