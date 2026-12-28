import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from MarioIdentifierInfer import main, predict_image


class ConstantModel(nn.Module):
    def __init__(self, logit: float) -> None:
        super().__init__()
        self.logit = logit
        self.input_shape = None

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        self.input_shape = tuple(image.shape)
        return image.new_full((image.shape[0], 1), self.logit)


class InferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.image_path = self.root / "input.png"
        Image.new("L", (32, 16), 128).save(self.image_path)

    def test_predict_image_resizes_rgb_input_and_returns_mario_probability(self) -> None:
        model = ConstantModel(2.0)

        probability = predict_image(model, self.image_path, torch.device("cpu"))

        self.assertAlmostEqual(probability, torch.sigmoid(torch.tensor(2.0)).item())
        self.assertEqual(model.input_shape, (1, 3, 224, 224))
        self.assertFalse(model.training)

    def test_predict_image_rejects_non_scalar_model_output(self) -> None:
        class InvalidModel(nn.Module):
            def forward(self, image: torch.Tensor) -> torch.Tensor:
                return image.new_zeros((1, 2))

        with self.assertRaisesRegex(ValueError, "Expected one model output"):
            predict_image(InvalidModel(), self.image_path, torch.device("cpu"))

    def test_cli_uses_default_weights_and_prints_classification(self) -> None:
        weights_path = self.root / "marioc_current.pth"
        weights_path.touch()
        model = ConstantModel(2.0)
        with mock.patch("MarioIdentifierInfer.DEFAULT_WEIGHTS", weights_path), \
             mock.patch("MarioIdentifierInfer.MarioC", return_value=model), \
             mock.patch("MarioIdentifierInfer.torch.load", return_value={}) as load_weights, \
             mock.patch.object(sys, "argv", ["MarioIdentifierInfer.py", str(self.image_path)]), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            main()

        self.assertEqual(load_weights.call_args.args[0], weights_path)
        self.assertIn("Mario\n", output.getvalue())
        self.assertIn("Mario probability:", output.getvalue())

    def test_cli_accepts_custom_weights_and_reports_not_mario(self) -> None:
        weights_path = self.root / "custom.pth"
        weights_path.touch()
        model = ConstantModel(-2.0)
        with mock.patch("MarioIdentifierInfer.MarioC", return_value=model), \
             mock.patch("MarioIdentifierInfer.torch.load", return_value={}) as load_weights, \
             mock.patch.object(
                 sys, "argv",
                 ["MarioIdentifierInfer.py", str(self.image_path), "--weights", str(weights_path)],
             ), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            main()

        self.assertEqual(load_weights.call_args.args[0], weights_path)
        self.assertTrue(output.getvalue().startswith("Not Mario\n"))


if __name__ == "__main__":
    unittest.main()
