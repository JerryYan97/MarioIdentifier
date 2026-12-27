from pathlib import Path
from typing import Callable

from datasets import load_dataset
from PIL import Image


def _prepare_sample(sample: dict, transform: Callable | None) -> dict:
    image = sample["image"].convert("RGB")
    return {"image": transform(image) if transform is not None else image}


def load_local_dataset(
    directory: Path,
    split: str,
    transform: Callable | None = None,
    shuffle_buffer: int = 0,
    seed: int = 42,
):
    if split not in ("train", "validation", "test"):
        raise ValueError(f"Unknown split: {split}")
    if shuffle_buffer < 0:
        raise ValueError("Shuffle buffer cannot be negative")
    shards = sorted(Path(directory).glob(f"{split}-*.tar"))
    if not shards:
        raise FileNotFoundError(f"No {split} shards found in {directory}")
    dataset = load_dataset(
        "webdataset",
        data_files={split: [str(path.resolve()) for path in shards]},
        split=split,
        streaming=True,
    )
    dataset = dataset.rename_columns({"png": "image", "cls": "label"})
    if shuffle_buffer:
        dataset = dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)
    return dataset.map(_prepare_sample, fn_kwargs={"transform": transform})
