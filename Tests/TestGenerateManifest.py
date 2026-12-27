import contextlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tools"))

from GenerateManifest import SOURCES, SPLITS, generate


class GenerateManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.data = Path(self.temporary.name)
        self.output = self.data / "manifest.json"
        for source in SOURCES:
            (self.data / source).mkdir()

    def image(self, source: str, name: str, contents: bytes) -> None:
        (self.data / source / name).write_bytes(contents)

    def generate(self, allow_removed: bool = False, imagenet_count: int | None = None) -> dict:
        with contextlib.redirect_stdout(None):
            generate(self.data, self.output, 42, allow_removed, imagenet_count)
        return json.loads(self.output.read_text(encoding="utf-8"))

    def flatten(self, manifest: dict) -> dict:
        return {
            record["path"]: {**record, "split": split}
            for split, records in manifest.items()
            for record in records
        }

    def test_stratified_splits_and_preserved_assignments(self) -> None:
        for source in SOURCES:
            for index in range(20):
                self.image(source, f"{index}.png", f"{source}{index}".encode())
        first = self.generate()
        self.assertEqual(list(first), list(SPLITS))
        self.assertTrue(all(set(record) == {"path", "label"} for records in first.values() for record in records))
        for source in SOURCES:
            splits = [record["split"] for record in self.flatten(first).values() if Path(record["path"]).parts[0] == source]
            self.assertEqual((splits.count("train"), splits.count("validation"), splits.count("test")), (14, 3, 3))
        self.image("MarioImagesRaw", "new.avif", b"new")
        second = self.generate()
        new_path = str(Path("MarioImagesRaw") / "new.avif")
        self.assertEqual(self.flatten(first), {path: record for path, record in self.flatten(second).items() if path != new_path})
        self.assertEqual(second, self.generate())

    def test_duplicates_stay_together_and_conflicting_labels_fail(self) -> None:
        self.image("OtherNintendoImagesRaw", "first.png", b"duplicate")
        self.generate()
        self.image("ImageNetNotMario", "second.jpg", b"duplicate")
        records = self.generate()
        self.assertEqual(len({record["split"] for record in self.flatten(records).values()}), 1)
        self.image("MarioImagesRaw", "conflict.png", b"duplicate")
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            self.generate()
        self.assertEqual(json.loads(self.output.read_text(encoding="utf-8")), records)

    def test_missing_image_requires_confirmation(self) -> None:
        self.image("MarioImagesRaw", "image.png", b"mario")
        records = self.generate()
        (self.data / "MarioImagesRaw" / "image.png").unlink()
        with self.assertRaisesRegex(ValueError, "--allow-removed"):
            self.generate()
        self.assertEqual(json.loads(self.output.read_text(encoding="utf-8")), records)
        self.assertEqual(self.generate(allow_removed=True), {split: [] for split in SPLITS})

    def test_imagenet_limit_preserves_other_sources_and_existing_splits(self) -> None:
        for source in SOURCES:
            for index in range(10):
                self.image(source, f"{index}.png", f"{source}{index}".encode())
        original = self.flatten(self.generate())
        limited = self.flatten(self.generate(imagenet_count=4))
        for source in SOURCES:
            source_paths = [path for path in limited if Path(path).parts[0] == source]
            self.assertEqual(len(source_paths), 4 if source == "ImageNetNotMario" else 10)
        self.assertEqual(limited, {path: original[path] for path in limited})
        self.assertEqual(limited, self.flatten(self.generate(imagenet_count=4)))
        expanded = self.flatten(self.generate(imagenet_count=6))
        self.assertEqual(limited, {path: expanded[path] for path in limited})
        self.assertEqual(len(expanded), 26)
        no_imagenet = self.flatten(self.generate(imagenet_count=0))
        self.assertEqual(len(no_imagenet), 20)
        self.assertTrue(all(Path(path).parts[0] != "ImageNetNotMario" for path in no_imagenet))

    def test_imagenet_limit_rejects_invalid_counts_without_writing(self) -> None:
        self.image("ImageNetNotMario", "image.jpg", b"image")
        original = self.generate()
        for count in (-1, 2):
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.generate(imagenet_count=count)
            self.assertEqual(json.loads(self.output.read_text(encoding="utf-8")), original)

    def test_imagenet_limit_does_not_hide_missing_images(self) -> None:
        self.image("ImageNetNotMario", "image.jpg", b"image")
        self.generate()
        (self.data / "ImageNetNotMario" / "image.jpg").unlink()
        with self.assertRaisesRegex(ValueError, "--allow-removed"):
            self.generate(imagenet_count=0)

    def test_imagenet_limit_cli(self) -> None:
        self.image("ImageNetNotMario", "first.jpg", b"first")
        self.image("ImageNetNotMario", "second.jpg", b"second")
        command = [
            sys.executable, str(Path(__file__).resolve().parent.parent / "Tools" / "GenerateManifest.py"),
            "--data-dir", str(self.data), "--imagenet-count",
        ]
        subprocess.run(command + ["1"], check=True, capture_output=True, text=True)
        self.assertEqual(len(self.flatten(json.loads(self.output.read_text(encoding="utf-8")))), 1)
        result = subprocess.run(command + ["-1"], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--imagenet-count must be non-negative", result.stderr)

    def test_migrates_list_without_changing_assignments(self) -> None:
        self.image("MarioImagesRaw", "first.png", b"first")
        self.image("MarioImagesRaw", "second.png", b"second")
        old_records = [
            {"path": str(Path("MarioImagesRaw") / "first.png"), "label": 1, "split": "test"},
            {"path": str(Path("MarioImagesRaw") / "second.png"), "label": 1, "split": "validation"},
        ]
        self.output.write_text(json.dumps(old_records), encoding="utf-8")
        result = self.generate()
        self.assertEqual(self.flatten(result), {record["path"]: record for record in old_records})
        self.assertEqual(result, self.generate())

    def test_rejects_duplicate_paths_across_splits(self) -> None:
        record = {"path": str(Path("MarioImagesRaw") / "first.png"), "label": 1}
        self.output.write_text(
            json.dumps({"train": [record], "validation": [], "test": [record]}), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "Duplicate path"):
            self.generate()


if __name__ == "__main__":
    unittest.main()
