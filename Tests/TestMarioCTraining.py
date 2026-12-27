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
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Tools"))

from ExportWebDataset import export
from MarioCTraining import atomic_save, checkpoint, create_run_directory, dataset_files, evaluate, main, make_loader, train
from WebDatasetLoader import load_local_dataset


class TinyModel(nn.Module):
    def __init__(self, **_kwargs) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(3, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.layers(image)

    def FreezeFeatures(self) -> None:
        pass


class InterruptProbeDataset(Dataset):
    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> int:
        signal.raise_signal(signal.SIGINT)
        return index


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
            "batch_size": 2, "shuffle_buffer": 3, "save_every_epochs": 5, "learning_rate": 0.01, "num_workers": 0,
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
        self.assert_resume_matches(0)

    def test_multiworker_interruption_and_resume_matches_uninterrupted_run(self) -> None:
        self.assert_resume_matches(2)

    def assert_resume_matches(self, num_workers: int) -> None:
        self.config["num_workers"] = num_workers
        if num_workers:
            self.config["epochs"] = 1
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
        self.assertEqual(resumed["epoch"], self.config["epochs"])

    def test_multiworker_loader_reads_every_sample_once(self) -> None:
        from torchvision import transforms

        dataset = load_local_dataset(self.dataset, "train", transform=transforms.ToTensor())
        loader = make_loader(dataset, batch_size=2, seed=42, num_workers=2)
        paths = [path for batch in loader for path in batch["json"]["path"]]
        self.assertCountEqual(paths, [f"train{index}.png" for index in range(5)])

    def test_worker_does_not_handle_ctrl_c(self) -> None:
        loader = make_loader(InterruptProbeDataset(), batch_size=1, seed=42, num_workers=1)
        self.assertEqual(next(iter(loader)).item(), 0)

    def test_interrupted_validation_saves_completed_training_progress(self) -> None:
        run_dir = self.root / "run"
        run_dir.mkdir()
        model, optimizer = self.make_model()
        with mock.patch("MarioCTraining.evaluate", return_value=None):
            self.assertFalse(train(self.initial_state(), model, optimizer, run_dir, lambda: False))
        saved = torch.load(run_dir / "latest.pth", weights_only=True)
        self.assertEqual((saved["epoch"], saved["batches"], saved["train_count"]), (0, 3, 5))

    def test_checkpoints_and_best_model_use_checkpoint_epochs(self) -> None:
        run = self.root / "schedule"
        run.mkdir()
        state = self.initial_state()
        state["config"]["epochs"] = 11
        model, optimizer = self.make_model()
        saved = []

        def capture_checkpoint(current, model, optimizer, path):
            saved.append((current["epoch"], current["batches"]))
            checkpoint(current, model, optimizer, path)

        losses = [1.0, 0.1, 0.2, 0.3, 0.5, 0.01, 0.9, 0.8, 0.7, 0.4, 0.3]
        validation = [{"loss": loss, "accuracy": 0.5, "precision": 0.5, "recall": 0.5} for loss in losses]
        with mock.patch("MarioCTraining.checkpoint", side_effect=capture_checkpoint), \
             mock.patch("MarioCTraining.evaluate", side_effect=validation), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(train(state, model, optimizer, run, lambda: False))
        self.assertEqual(saved, [(5, 0), (10, 0), (11, 0)])
        latest = torch.load(run / "latest.pth", weights_only=True)
        self.assertEqual((latest["epoch"], latest["best_loss"]), (11, 0.3))
        self.assertEqual(latest["history"][5]["loss"], 0.01)
        self.assertTrue((run / "best.pth").is_file())

    def test_failure_after_checkpoint_preserves_five_epoch_progress(self) -> None:
        run = self.root / "failure"
        run.mkdir()
        state = self.initial_state()
        state["config"]["epochs"] = 7
        model, optimizer = self.make_model()
        metric = {"loss": 0.5, "accuracy": 0.5, "precision": 0.5, "recall": 0.5}
        with mock.patch("MarioCTraining.evaluate", side_effect=[metric] * 5 + [RuntimeError("failure")]), \
             contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "failure"):
            train(state, model, optimizer, run, lambda: False)
        latest = torch.load(run / "latest.pth", weights_only=True)
        self.assertEqual((latest["epoch"], len(latest["history"])), (5, 5))

    def test_failure_before_first_checkpoint_has_no_resume_file(self) -> None:
        run = self.root / "early-failure"
        run.mkdir()
        state = self.initial_state()
        state["config"]["epochs"] = 7
        model, optimizer = self.make_model()
        with mock.patch("MarioCTraining.evaluate", side_effect=RuntimeError("failure")), \
             contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "failure"):
            train(state, model, optimizer, run, lambda: False)
        self.assertFalse((run / "latest.pth").exists())

    def test_custom_epoch_interval(self) -> None:
        run = self.root / "custom-schedule"
        run.mkdir()
        state = self.initial_state()
        state["config"].update(epochs=3, save_every_epochs=2)
        model, optimizer = self.make_model()
        saved = []

        def capture_checkpoint(current, model, optimizer, path):
            saved.append(current["epoch"])
            checkpoint(current, model, optimizer, path)

        with mock.patch("MarioCTraining.checkpoint", side_effect=capture_checkpoint), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(train(state, model, optimizer, run, lambda: False))
        self.assertEqual(saved, [2, 3])

    def test_stop_before_first_checkpoint_saves_progress_without_best_model(self) -> None:
        run = self.root / "stop-early"
        run.mkdir()
        model, optimizer = self.make_model()
        steps = 0
        original_step = optimizer.step

        def count_step(*args, **kwargs):
            nonlocal steps
            result = original_step(*args, **kwargs)
            steps += 1
            return result

        with mock.patch.object(optimizer, "step", side_effect=count_step), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(train(self.initial_state(), model, optimizer, run, lambda: steps == 4))
        saved = torch.load(run / "latest.pth", weights_only=True)
        self.assertEqual((saved["epoch"], saved["batches"]), (1, 1))
        self.assertFalse((run / "best.pth").exists())

    def test_predecoded_data_trains_like_png_data(self) -> None:
        cached = self.root / "predecoded"
        with contextlib.redirect_stdout(io.StringIO()):
            export(self.dataset.parent, cached, 2, 42, predecoded=True)
        results = []
        for directory, name in ((self.dataset, "original-run"), (cached, "cached-run")):
            run = self.root / name
            run.mkdir()
            state = self.initial_state()
            state["config"]["data_dir"] = str(directory)
            state["config"]["epochs"] = 1
            model, optimizer = self.make_model()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(train(state, model, optimizer, run, lambda: False))
            results.append(torch.load(run / "latest.pth", weights_only=True))
        self.assertEqual(results[0]["history"], results[1]["history"])
        for name, value in results[0]["model"].items():
            torch.testing.assert_close(value, results[1]["model"][name], rtol=0, atol=0)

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
            "--num-workers", "0",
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
            self.assertEqual(saved["config"]["num_workers"], 0)
            del saved["config"]["num_workers"]
            del saved["config"]["save_every_epochs"]
            saved["config"]["save_every"] = 1
            torch.save(saved, latest)
            with mock.patch.object(sys, "argv", ["MarioCTraining.py", "--resume", str(runs / "v001")]), \
                 mock.patch("MarioCTraining.checkpoint", wraps=checkpoint) as checkpoint_mock:
                main()
            self.assertEqual(checkpoint_mock.call_count, 1)
            resumed = torch.load(latest, weights_only=True)
            self.assertEqual(resumed["epoch"], 1)
            self.assertEqual(resumed["config"]["save_every_epochs"], 5)
            self.assertNotIn("save_every", resumed["config"])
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

    def test_cli_default_workers_and_invalid_options(self) -> None:
        initial = self.root / "initial.pth"
        torch.save(TinyModel().state_dict(), initial)
        args = [
            "MarioCTraining.py", "--data-dir", str(self.dataset), "--initial-weights", str(initial),
            "--runs-dir", str(self.root / "runs"), "--epochs", "1", "--device", "cpu",
        ]
        with mock.patch("MarioCTraining.MarioC", TinyModel), \
             mock.patch("MarioCTraining.train", return_value=True) as mock_train, \
             contextlib.redirect_stdout(io.StringIO()):
            for cpus, expected in ((16, 8), (1, 1), (None, 1)):
                with self.subTest(cpus=cpus), mock.patch("MarioCTraining.os.cpu_count", return_value=cpus), \
                     mock.patch.object(sys, "argv", args):
                    main()
                    self.assertEqual(mock_train.call_args.args[0]["config"]["num_workers"], expected)
            with mock.patch.object(sys, "argv", args + ["--num-workers", "-1"]), \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main()
            for option in (["--save-every-epochs", "0"], ["--save-every", "100"]):
                with self.subTest(option=option), mock.patch.object(sys, "argv", args + option), \
                     contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main()
            with mock.patch.object(sys, "argv", ["MarioCTraining.py", "--resume", "run", "--num-workers", "2"]), \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main()


if __name__ == "__main__":
    unittest.main()
