import json
import tempfile
import unittest
from pathlib import Path

from calibration_lens.cli import main
from calibration_lens.core import DataValidationError, brier_score, calibration_report, load_predictions, log_loss, reliability_bins


class CalibrationTests(unittest.TestCase):
    def test_perfect_predictions_have_zero_brier_and_ece(self):
        predictions = [(0.0, 0), (1.0, 1), (0.0, 0), (1.0, 1)]
        self.assertEqual(brier_score(predictions), 0.0)
        report = calibration_report(predictions, bins=2)
        self.assertEqual(report["summary"]["expected_calibration_error"], 0.0)

    def test_known_brier_score(self):
        predictions = [(0.8, 1), (0.4, 0)]
        self.assertAlmostEqual(brier_score(predictions), 0.1)
        self.assertGreater(log_loss(predictions), 0.0)

    def test_reliability_bins_cover_all_samples(self):
        bins = reliability_bins([(0.1, 0), (0.2, 1), (0.9, 1)], bins=5)
        self.assertEqual(sum(bucket.count for bucket in bins), 3)
        self.assertEqual(len(bins), 5)

    def test_invalid_probability_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.csv"
            path.write_text("probability,actual\n1.2,1\n", encoding="utf-8")
            with self.assertRaises(DataValidationError):
                load_predictions(path)

    def test_cli_writes_json(self):
        root = Path(__file__).parents[1]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            code = main(["--data", str(root / "examples/predictions.csv"), "--bins", "4", "--output", str(output)])
            self.assertEqual(code, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["samples"], 12)


if __name__ == "__main__":
    unittest.main()
