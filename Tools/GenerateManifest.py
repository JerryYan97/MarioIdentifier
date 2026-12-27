import argparse
import hashlib
import json
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SOURCES = {
    "MarioImagesRaw": 1,
    "OtherNintendoImagesRaw": 0,
    "ImageNetNotMario": 0,
}
EXTENSIONS = {".avif", ".bmp", ".gif", ".jpeg", ".jpg", ".png", ".webp"}
SPLITS = ("train", "validation", "test")
WEIGHTS = (0.70, 0.15, 0.15)


def load_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    if isinstance(data, list):
        records = ((record, None) for record in data)
    elif (
        isinstance(data, dict)
        and set(data) == set(SPLITS)
        and all(isinstance(data[split], list) for split in SPLITS)
    ):
        records = ((record, split) for split in SPLITS for record in data[split])
    else:
        raise ValueError(f"Expected a list or a dictionary of split lists in {path}")
    result = {}
    for record, split in records:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("path"), str)
            or type(record.get("label")) is not int
            or record["label"] not in (0, 1)
            or (split is None and record.get("split") not in SPLITS)
            or (split is not None and "split" in record)
        ):
            raise ValueError(f"Invalid record in {path}: {record!r}")
        if record["path"] in result:
            raise ValueError(f"Duplicate path in {path}: {record['path']}")
        result[record["path"]] = {
            "path": record["path"],
            "label": record["label"],
            "split": split if split is not None else record["split"],
        }
    return result


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_targets(total: int) -> dict[str, int]:
    raw = [total * weight for weight in WEIGHTS]
    counts = [int(value) for value in raw]
    for index in sorted(range(len(SPLITS)), key=lambda i: raw[i] - counts[i], reverse=True)[
        : total - sum(counts)
    ]:
        counts[index] += 1
    return dict(zip(SPLITS, counts))


def generate(
    data_dir: Path, output: Path, seed: int, allow_removed: bool, imagenet_count: int | None = None
) -> None:
    if imagenet_count is not None and imagenet_count < 0:
        raise ValueError("ImageNet image count must be non-negative.")
    previous = load_manifest(output)
    groups = defaultdict(list)
    paths = set()
    source_totals = Counter()

    for source, label in SOURCES.items():
        directory = data_dir / source
        if not directory.is_dir():
            raise FileNotFoundError(f"Image directory not found: {directory}")
        images = [
            image for image in sorted(directory.rglob("*"))
            if image.is_file() and image.suffix.lower() in EXTENSIONS
        ]
        paths.update(str(image.relative_to(data_dir)) for image in images)
        if source == "ImageNetNotMario" and imagenet_count is not None:
            if imagenet_count > len(images):
                raise ValueError(
                    f"Requested {imagenet_count} ImageNet images, but only {len(images)} are available."
                )
            random.Random(seed).shuffle(images)
            images = images[:imagenet_count]
        for image in images:
            relative = str(image.relative_to(data_dir))
            source_totals[source] += 1
            old = previous.get(relative)
            if old is not None and old["label"] != label:
                raise ValueError(f"Existing label conflicts with source directory: {relative}")
            groups[file_digest(image)].append((relative, source, label))

    removed = sorted(previous.keys() - paths)
    if removed and not allow_removed:
        raise ValueError(
            f"{len(removed)} previously recorded image(s) are missing, including {removed[0]!r}. "
            "Restore them or rerun with --allow-removed to remove their records."
        )

    targets = {source: split_targets(source_totals[source]) for source in SOURCES}
    assigned = {source: Counter() for source in SOURCES}
    group_splits = {}
    unassigned = []

    for digest, images in sorted(groups.items()):
        labels = {label for _, _, label in images}
        if len(labels) != 1:
            raise ValueError(f"Identical images have conflicting labels: {[item[0] for item in images]}")
        old_splits = {previous[path]["split"] for path, _, _ in images if path in previous}
        if len(old_splits) > 1:
            raise ValueError(f"Identical images are in different existing splits: {[item[0] for item in images]}")
        if not old_splits:
            unassigned.append((digest, images))
            continue
        split = old_splits.pop()
        group_splits[digest] = split
        for _, source, _ in images:
            assigned[source][split] += 1

    random.Random(seed).shuffle(unassigned)
    for digest, images in unassigned:
        sources = Counter(source for _, source, _ in images)
        split = max(
            SPLITS,
            key=lambda name: sum(
                count * (targets[source][name] - assigned[source][name])
                for source, count in sources.items()
            ),
        )
        group_splits[digest] = split
        for source, count in sources.items():
            assigned[source][split] += count

    records = sorted(
        (
            {"path": path, "label": label, "split": group_splits[digest]}
            for digest, images in groups.items()
            for path, _, label in images
        ),
        key=lambda record: record["path"],
    )
    split_records = {split: [] for split in SPLITS}
    for record in records:
        split_records[record["split"]].append({"path": record["path"], "label": record["label"]})
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, delete=False
        ) as file:
            temp_path = Path(file.name)
            json.dump(split_records, file, indent=2, ensure_ascii=False)
            file.write("\n")
        temp_path.replace(output)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()

    print(f"Saved {len(records):,} records to {output}")
    if removed:
        print(f"Removed {len(removed):,} missing records from the manifest.")
    excluded = previous.keys() & paths - {
        path for images in groups.values() for path, _, _ in images
    }
    if excluded:
        print(f"Excluded {len(excluded):,} previously recorded image(s) due to the ImageNet limit.")
    for source in SOURCES:
        counts = ", ".join(f"{split}={assigned[source][split]:,}" for split in SPLITS)
        print(f"{source}: {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or update the image dataset manifest.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Directory containing image sources.")
    parser.add_argument("--output", type=Path, help="Manifest path (default: DATA_DIR\\manifest.json).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for assigning new images.")
    parser.add_argument(
        "--imagenet-count",
        type=int,
        help="Number of ImageNetNotMario images to include (default: all).",
    )
    parser.add_argument(
        "--allow-removed", action="store_true", help="Remove records for images no longer present."
    )
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    output = args.output.resolve() if args.output else data_dir / "manifest.json"
    if args.imagenet_count is not None and args.imagenet_count < 0:
        parser.error("--imagenet-count must be non-negative")
    generate(data_dir, output, args.seed, args.allow_removed, args.imagenet_count)


if __name__ == "__main__":
    main()
