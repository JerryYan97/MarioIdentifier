import contextlib
import json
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

    def generate(self, allow_removed: bool = False) -> dict:
        with contextlib.redirect_stdout(None):
            generate(self.data, self.output, 42, allow_removed)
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
