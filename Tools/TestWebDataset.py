import contextlib
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from datasets import load_dataset
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

from ExportWebDataset import export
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


if __name__ == "__main__":
    unittest.main()
