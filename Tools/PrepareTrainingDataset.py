import argparse
from pathlib import Path

from ExportWebDataset import DATA_DIR, DEFAULT_WORKERS, export


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export predecoded, resized RGB WebDataset shards for MarioC training."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Raw images and manifest directory.")
    parser.add_argument(
        "--output", type=Path, default=DATA_DIR / "webdataset-predecoded", help="New output directory."
    )
    parser.add_argument("--shard-size", type=int, default=1000, help="Maximum images per shard.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for shuffling within each split.")
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS, help="Parallel shard processes (1-61; default: %(default)s)."
    )
    args = parser.parse_args()
    export(args.data_dir, args.output, args.shard_size, args.seed, predecoded=True, workers=args.workers)


if __name__ == "__main__":
    main()
