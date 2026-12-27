import contextlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from datasets import load_dataset
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Tools"))

from ExportWebDataset import add_bytes, export
from WebDatasetLoader import load_local_dataset


class WebDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.data = Path(self.temporary.name) / "data"
        self.data.mkdir()
        self.output = self.data / "webdataset"

    def write_manifest(self, records: dict) -> None:
        (self.data / "manifest.json").write_text(json.dumps(records), encoding="utf-8")

    def image(self, name: str, color: str) -> None:
        path = self.data / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (4, 4), color).save(path)

    def export(self, size: int = 1) -> None:
        with contextlib.redirect_stdout(None):
            export(self.data, self.output, size, 42)

    def test_round_trip_preserves_splits_labels_and_original_paths(self) -> None:
        self.image("MarioImagesRaw/one.png", "red")
        self.image("ImageNetNotMario/two.jpg", "blue")
        self.image("OtherNintendoImagesRaw/three.webp", "green")
        self.write_manifest(
            {
                "train": [
                    {"path": "MarioImagesRaw\\one.png", "label": 1},
                    {"path": "ImageNetNotMario\\two.jpg", "label": 0},
                ],
                "validation": [{"path": "OtherNintendoImagesRaw/three.webp", "label": 0}],
                "test": [],
            }
        )
        self.export()
        self.assertEqual(len(list(self.output.glob("train-*.tar"))), 2)
        self.assertEqual(len(list(self.output.glob("validation-*.tar"))), 1)
        self.assertEqual(list(self.output.glob("test-*.tar")), [])
        train = list(load_local_dataset(self.output, "train"))
        validation = list(load_local_dataset(self.output, "validation"))
        self.assertEqual(
            {(sample["json"]["path"], sample["label"]) for sample in train},
            {("MarioImagesRaw\\one.png", 1), ("ImageNetNotMario\\two.jpg", 0)},
        )
        self.assertEqual(validation[0]["json"]["path"], "OtherNintendoImagesRaw/three.webp")
        self.assertEqual(validation[0]["label"], 0)
        self.assertTrue(all(sample["image"].mode == "RGB" for sample in train + validation))
        with tarfile.open(self.output / "train-00000.tar") as archive:
            self.assertEqual([Path(name).suffix for name in archive.getnames()], [".png", ".cls", ".json"])
        automatic = load_dataset("webdataset", data_dir=str(self.output), streaming=True)
        self.assertEqual(set(automatic), {"train", "validation"})
        self.assertEqual(len(list(automatic["train"])), 2)
        loader = DataLoader(
            load_local_dataset(self.output, "train", transform=transforms.ToTensor()),
            batch_size=2,
            num_workers=0,
        )
        batch = next(iter(loader))
        self.assertEqual(tuple(batch["image"].shape), (2, 3, 4, 4))
        self.assertEqual(sorted(batch["label"].tolist()), [0, 1])
        with self.assertRaises(FileNotFoundError):
            load_local_dataset(self.output, "test")

    def test_missing_or_invalid_paths_and_failed_conversion_leave_no_output(self) -> None:
        for path, error in [
            ("missing.jpg", FileNotFoundError),
            ("..\\outside.jpg", ValueError),
            ("C:\\outside.jpg", ValueError),
        ]:
            with self.subTest(path=path):
                self.write_manifest({"train": [{"path": path, "label": 0}], "validation": [], "test": []})
                with self.assertRaises(error):
                    self.export()
                self.assertFalse(self.output.exists())
        (self.data / "broken.jpg").write_bytes(b"not an image")
        self.write_manifest({"train": [{"path": "broken.jpg", "label": 0}], "validation": [], "test": []})
        with self.assertRaises(OSError):
            self.export()
        self.assertFalse(self.output.exists())

    def test_existing_output_is_not_overwritten(self) -> None:
        self.write_manifest({"train": [], "validation": [], "test": []})
        self.output.mkdir()
        marker = self.output / "keep.txt"
        marker.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertEqual(marker.read_text(encoding="utf-8"), "keep")

    def test_transform_and_invalid_loader_options(self) -> None:
        self.image("example.png", "red")
        self.write_manifest(
            {"train": [{"path": "example.png", "label": 1}], "validation": [], "test": []}
        )
        self.export()
        sample = next(iter(load_local_dataset(self.output, "train", transform=lambda image: image.size)))
        self.assertEqual(sample["image"], (4, 4))
        with self.assertRaises(ValueError):
            load_local_dataset(self.output, "unknown")
        with self.assertRaises(ValueError):
            load_local_dataset(self.output, "train", shuffle_buffer=-1)

    def test_predecoded_export_matches_original_training_inputs(self) -> None:
        image = Image.new("RGB", (37, 19))
        image.putdata([((x * 7) % 256, (y * 13) % 256, (x * y) % 256)
                       for y in range(19) for x in range(37)])
        image.save(self.data / "example.png")
        exif = Image.Exif()
        exif[274] = 6
        image.save(self.data / "second.jpg", exif=exif)
        self.image("third.png", "green")
        self.write_manifest({
            "train": [{"path": "example.png", "label": 1}],
            "validation": [{"path": "second.jpg", "label": 0}],
            "test": [{"path": "third.png", "label": 0}],
        })
        self.export()
        cached = self.data / "predecoded"
        with contextlib.redirect_stdout(None):
            export(self.data, cached, 1, 42, predecoded=True)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        for split in ("train", "validation", "test"):
            original = next(iter(load_local_dataset(self.output, split, transform=transform)))
            prepared = next(iter(load_local_dataset(cached, split, transform=transform)))
            self.assertEqual(prepared["label"], original["label"])
            self.assertEqual(prepared["json"], original["json"])
            torch.testing.assert_close(prepared["image"], original["image"], rtol=0, atol=0)
            with tarfile.open(cached / f"{split}-00000.tar") as archive:
                pixels = archive.extractfile("000000000.pixels").read()
                self.assertEqual(len(pixels), 224 * 224 * 3)
        sample = next(iter(load_local_dataset(cached, "train")))
        self.assertEqual((sample["image"].mode, sample["image"].size), ("RGB", (224, 224)))

    def test_predecoded_export_keeps_existing_output_and_rejects_bad_images(self) -> None:
        self.write_manifest({"train": [{"path": "broken.jpg", "label": 1}], "validation": [], "test": []})
        (self.data / "broken.jpg").write_bytes(b"not an image")
        with self.assertRaises(OSError):
            export(self.data, self.output, 1, 42, predecoded=True)
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            export(self.data, self.output, 1, 42, predecoded=True)

    def test_predecoded_generator_cli(self) -> None:
        self.image("example.png", "red")
        self.write_manifest({"train": [{"path": "example.png", "label": 1}], "validation": [], "test": []})
        subprocess.run(
            [sys.executable, str(ROOT / "Tools" / "PrepareTrainingDataset.py"),
             "--data-dir", str(self.data), "--output", str(self.output), "--shard-size", "1"],
            check=True, capture_output=True, text=True,
        )
        sample = next(iter(load_local_dataset(self.output, "train", transform=transforms.ToTensor())))
        self.assertEqual((tuple(sample["image"].shape), sample["label"]), ((3, 224, 224), 1))

    def test_parallel_export_matches_sequential(self) -> None:
        for index in range(4):
            self.image(f"{index}.png", ("red", "green", "blue", "yellow")[index])
        self.write_manifest({
            "train": [{"path": f"{index}.png", "label": index % 2} for index in range(3)],
            "validation": [{"path": "3.png", "label": 0}],
            "test": [],
        })
        for predecoded in (False, True):
            with self.subTest(predecoded=predecoded):
                sequential = self.data / f"sequential-{predecoded}"
                parallel = self.data / f"parallel-{predecoded}"
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    export(self.data, sequential, 2, 42, predecoded=predecoded, workers=1)
                    export(self.data, parallel, 2, 42, predecoded=predecoded, workers=2)
                self.assertIn("Preprocessing and export completed in ", output.getvalue())
                names = sorted(path.name for path in sequential.glob("*.tar"))
                self.assertEqual(names, sorted(path.name for path in parallel.glob("*.tar")))
                for name in names:
                    self.assertEqual((sequential / name).read_bytes(), (parallel / name).read_bytes())

    def test_parallel_failure_does_not_publish_partial_output(self) -> None:
        self.image("good.png", "red")
        (self.data / "broken.jpg").write_bytes(b"not an image")
        self.write_manifest({
            "train": [{"path": "good.png", "label": 1}, {"path": "broken.jpg", "label": 0}],
            "validation": [], "test": [],
        })
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(OSError):
            export(self.data, self.output, 1, 42, predecoded=True, workers=2)
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.data.glob(".webdataset-*")))

    def test_invalid_worker_count(self) -> None:
        for workers in (0, 62):
            with self.subTest(workers=workers), self.assertRaisesRegex(ValueError, "Workers"):
                export(self.data, self.output, 1, 42, workers=workers)

    def test_predecoded_loader_rejects_invalid_pixel_length(self) -> None:
        self.image("example.png", "red")
        self.write_manifest({"train": [{"path": "example.png", "label": 1}], "validation": [], "test": []})
        with contextlib.redirect_stdout(None):
            export(self.data, self.output, 1, 42, predecoded=True)
        shard = self.output / "train-00000.tar"
        with tarfile.open(shard) as archive:
            samples = [(member.name, archive.extractfile(member).read()) for member in archive]
        with tarfile.open(shard, "w") as archive:
            for name, content in samples:
                add_bytes(archive, name, content[:-1] if name.endswith(".pixels") else content)
        with self.assertRaisesRegex(ValueError, "Invalid predecoded RGB image size"):
            list(load_local_dataset(self.output, "train"))


if __name__ == "__main__":
    unittest.main()
