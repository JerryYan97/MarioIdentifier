import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from MarioCEvaluation import evaluate, main


class TinyModel(nn.Module):
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return image


class EvaluationTests(unittest.TestCase):
    def test_metrics_and_misclassified_paths(self) -> None:
        model = nn.Identity()
        batches = [{
            "image": torch.tensor([[2.0], [1.0], [-1.0], [-2.0]]),
            "label": torch.tensor([1, 0, 1, 0]),
            "json": {"path": ["Mario/a.png", "Mario/b.png", "Other/c.png", "Other/d.png"]},
        }]
        metrics = evaluate(model, batches, torch.device("cpu"))
        self.assertEqual(
            (metrics["accuracy"], metrics["precision"], metrics["recall"]),
            (0.5, 0.5, 0.5),
        )
        self.assertEqual(metrics["false_negative_paths"], ["Other/c.png"])
        self.assertEqual(metrics["false_positive_paths"], ["Mario/b.png"])

    def test_empty_validation_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            evaluate(nn.Identity(), [], torch.device("cpu"))

    def test_cli_default_weights_and_test_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weights = root / "marioc_current.pth"
            torch.save({}, weights)
            data = root / "webdataset"
            data.mkdir()
            fake_dataset = object()
            fake_metrics = {
                "loss": 0.25,
                "accuracy": 0.75,
                "precision": 0.8,
                "recall": 0.7,
                "false_negative_paths": [],
                "false_positive_paths": [],
            }
            with mock.patch("MarioCEvaluation.DEFAULT_WEIGHTS", weights), \
                 mock.patch("MarioCEvaluation.DEFAULT_DATA_DIR", data), \
                 mock.patch("MarioCEvaluation.load_local_dataset", return_value=fake_dataset) as load, \
                 mock.patch("MarioCEvaluation.make_loader", return_value=[]), \
                 mock.patch("MarioCEvaluation.MarioC", return_value=TinyModel()), \
                 mock.patch("MarioCEvaluation.torch.load", return_value={}), \
                 mock.patch("MarioCEvaluation.evaluate", return_value=fake_metrics), \
                 mock.patch.object(sys, "argv", ["MarioCEvaluation.py"]), \
                 contextlib.redirect_stdout(io.StringIO()):
                main()
            self.assertEqual(load.call_args.args[1], "test")


if __name__ == "__main__":
    unittest.main()
