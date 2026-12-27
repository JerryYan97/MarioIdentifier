import argparse
import io
import json
import random
import tarfile
import tempfile
from pathlib import Path, PureWindowsPath

from PIL import Image

from GenerateManifest import DATA_DIR, SPLITS, load_manifest


def image_path(data_dir: Path, relative: str) -> Path:
    path = PureWindowsPath(relative)
    if path.is_absolute() or path.drive or not path.parts or ".." in path.parts:
        raise ValueError(f"Invalid manifest path: {relative!r}")
    result = data_dir.joinpath(*path.parts).resolve()
    if not result.is_relative_to(data_dir):
        raise ValueError(f"Image is outside the data directory: {relative!r}")
    if not result.is_file():
        raise FileNotFoundError(f"Manifest image not found: {result}")
    return result


def add_bytes(archive: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


def export(data_dir: Path, output: Path, shard_size: int, seed: int) -> None:
    if shard_size < 1:
        raise ValueError("Shard size must be at least 1")
    data_dir = data_dir.resolve()
    output = output.resolve()
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    records = load_manifest(manifest_path)
    by_split = {split: [] for split in SPLITS}
    for record in records.values():
        by_split[record["split"]].append((record, image_path(data_dir, record["path"])))

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staging = Path(temp)
        for split, samples in by_split.items():
            samples.sort(key=lambda item: item[0]["path"])
            random.Random(seed).shuffle(samples)
            for start in range(0, len(samples), shard_size):
                shard = staging / f"{split}-{start // shard_size:05d}.tar"
                with tarfile.open(shard, "w") as archive:
                    for index, (record, path) in enumerate(samples[start : start + shard_size], start):
                        key = f"{index:09d}"
                        with Image.open(path) as image:
                            png = io.BytesIO()
                            image.convert("RGB").save(png, format="PNG")
                        add_bytes(archive, f"{key}.png", png.getvalue())
                        add_bytes(archive, f"{key}.cls", str(record["label"]).encode("ascii"))
                        metadata = json.dumps({"path": record["path"]}, ensure_ascii=False).encode("utf-8")
                        add_bytes(archive, f"{key}.json", metadata)
            print(f"{split}: {len(samples):,} samples")
        staging.rename(output)
    print(f"Saved WebDataset shards to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export manifest splits as WebDataset TAR shards.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Raw images and manifest directory.")
    parser.add_argument(
        "--output", type=Path, default=DATA_DIR / "webdataset", help="New output directory."
    )
    parser.add_argument("--shard-size", type=int, default=1000, help="Maximum images per shard.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for shuffling within each split.")
    args = parser.parse_args()
    export(args.data_dir, args.output, args.shard_size, args.seed)


if __name__ == "__main__":
    main()
