import contextlib
import io
import json
import signal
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

from ExportWebDataset import export
from MarioCTraining import atomic_save, create_run_directory, dataset_files, evaluate, main, train


class TinyModel(nn.Module):
    def __init__(self, **_kwargs) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(3, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.layers(image)

    def FreezeFeatures(self) -> None:
        pass


class TrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        data = self.root / "data"
        data.mkdir()
        records = {"train": [], "validation": [], "test": []}
        for split, count in (("train", 5), ("validation", 2)):
            for index in range(count):
                name = f"{split}{index}.png"
                Image.new("RGB", (4, 4), (index * 30, 20, 50)).save(data / name)
                records[split].append({"path": name, "label": index % 2})
        (data / "manifest.json").write_text(json.dumps(records), encoding="utf-8")
        self.dataset = data / "webdataset"
        with contextlib.redirect_stdout(io.StringIO()):
            export(data, self.dataset, 2, 42)
        self.config = {
            "data_dir": str(self.dataset), "device": "cpu", "seed": 42, "epochs": 2,
            "batch_size": 2, "shuffle_buffer": 3, "save_every": 2, "learning_rate": 0.01,
        }

    def initial_state(self) -> dict:
        return {
            "config": self.config.copy(), "dataset_files": dataset_files(self.dataset),
            "epoch": 0, "batches": 0, "train_loss_sum": 0.0, "train_count": 0,
            "best_loss": None, "history": [],
        }

    def make_model(self):
        torch.manual_seed(42)
        model = TinyModel()
        return model, torch.optim.Adam(model.parameters(), lr=0.01)

    def test_interruption_and_resume_matches_uninterrupted_run(self) -> None:
        full_dir = self.root / "full"
        resumed_dir = self.root / "resumed"
        full_dir.mkdir()
        resumed_dir.mkdir()
        model, optimizer = self.make_model()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(train(self.initial_state(), model, optimizer, full_dir, lambda: False))
        full = torch.load(full_dir / "latest.pth", weights_only=True)

        model, optimizer = self.make_model()
        stopped = False
        original_step = optimizer.step

        def stop_after_step(*args, **kwargs):
            nonlocal stopped
            result = original_step(*args, **kwargs)
            stopped = True
            return result

        with mock.patch.object(optimizer, "step", side_effect=stop_after_step):
            self.assertFalse(train(self.initial_state(), model, optimizer, resumed_dir, lambda: stopped))
        saved = torch.load(resumed_dir / "latest.pth", weights_only=True)
        self.assertEqual((saved["epoch"], saved["batches"]), (0, 1))

        model, optimizer = self.make_model()
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(train(saved, model, optimizer, resumed_dir, lambda: False))
        resumed = torch.load(resumed_dir / "latest.pth", weights_only=True)
        self.assertEqual(resumed["history"], full["history"])
        for name, value in full["model"].items():
            torch.testing.assert_close(resumed["model"][name], value, rtol=0, atol=0)
        self.assertTrue((resumed_dir / "best.pth").is_file())
        self.assertEqual(resumed["epoch"], 2)

    def test_interrupted_validation_saves_completed_training_progress(self) -> None:
        run_dir = self.root / "run"
        run_dir.mkdir()
        model, optimizer = self.make_model()
        with mock.patch("MarioCTraining.evaluate", return_value=None):
            self.assertFalse(train(self.initial_state(), model, optimizer, run_dir, lambda: False))
        saved = torch.load(run_dir / "latest.pth", weights_only=True)
        self.assertEqual((saved["epoch"], saved["batches"], saved["train_count"]), (0, 3, 5))

    def test_metrics_and_empty_validation(self) -> None:
        model = nn.Identity()
        batches = [{"image": torch.tensor([[2.0], [1.0], [-1.0], [-2.0]]),
                    "label": torch.tensor([1, 0, 1, 0])}]
        metrics = evaluate(model, batches, torch.device("cpu"), lambda: False)
        self.assertEqual((metrics["accuracy"], metrics["precision"], metrics["recall"]), (0.5, 0.5, 0.5))
        with self.assertRaisesRegex(ValueError, "empty"):
            evaluate(model, [], torch.device("cpu"), lambda: False)

    def test_versions_and_changed_shards(self) -> None:
        runs = self.root / "runs"
        self.assertEqual(create_run_directory(runs).name, "v001")
        (runs / "v003").mkdir()
        self.assertEqual(create_run_directory(runs).name, "v004")
        before = dataset_files(self.dataset)
        shard = next(self.dataset.glob("train-*.tar"))
        with shard.open("ab") as output:
            output.write(b"changed")
        self.assertNotEqual(before, dataset_files(self.dataset))

    def test_failed_save_preserves_previous_checkpoint(self) -> None:
        path = self.root / "latest.pth"
        atomic_save({"value": 1}, path)
        with mock.patch("MarioCTraining.torch.save", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                atomic_save({"value": 2}, path)
        self.assertEqual(torch.load(path, weights_only=True), {"value": 1})
        self.assertEqual(list(self.root.glob(".latest.pth-*")), [])

    def test_cli_interrupt_resume_and_new_version(self) -> None:
        initial = self.root / "initial.pth"
        torch.save(TinyModel().state_dict(), initial)
        runs = self.root / "runs"
        args = [
            "MarioCTraining.py", "--data-dir", str(self.dataset), "--initial-weights", str(initial),
            "--runs-dir", str(runs), "--epochs", "1", "--batch-size", "2", "--device", "cpu",
        ]
        original_step = torch.optim.Adam.step
        interrupted = False

        def stop_after_step(optimizer, *args, **kwargs):
            nonlocal interrupted
            result = original_step(optimizer, *args, **kwargs)
            if not interrupted:
                interrupted = True
                signal.raise_signal(signal.SIGINT)
            return result

        with mock.patch("MarioCTraining.MarioC", TinyModel), contextlib.redirect_stdout(io.StringIO()):
            with mock.patch.object(sys, "argv", args), mock.patch.object(torch.optim.Adam, "step", stop_after_step):
                main()
            latest = runs / "v001" / "latest.pth"
            saved = torch.load(latest, weights_only=True)
            self.assertEqual((saved["epoch"], saved["batches"]), (0, 1))
            with mock.patch.object(sys, "argv", ["MarioCTraining.py", "--resume", str(runs / "v001")]):
                main()
            self.assertEqual(torch.load(latest, weights_only=True)["epoch"], 1)
            self.assertTrue((runs / "v001" / "best.pth").is_file())
            with mock.patch.object(sys, "argv", args):
                main()
            self.assertTrue((runs / "v002" / "best.pth").is_file())
            shard = next(self.dataset.glob("train-*.tar"))
            with shard.open("ab") as output:
                output.write(b"changed")
            with mock.patch.object(sys, "argv", ["MarioCTraining.py", "--resume", str(runs / "v001")]):
                with self.assertRaisesRegex(RuntimeError, "Dataset shards changed"):
                    main()


if __name__ == "__main__":
    unittest.main()
