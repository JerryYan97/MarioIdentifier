from pathlib import Path
from typing import Callable

from datasets import load_dataset
from PIL import Image


def _prepare_sample(sample: dict, transform: Callable | None, predecoded: bool) -> dict:
    if predecoded:
        pixels = sample["image"]
        if len(pixels) != 224 * 224 * 3:
            raise ValueError(f"Invalid predecoded RGB image size: {len(pixels)} bytes")
        image = Image.frombytes("RGB", (224, 224), pixels)
    else:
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
    columns = dataset.column_names
    if columns is None or ("png" in columns) == ("pixels" in columns):
        raise ValueError("Dataset must contain exactly one of the png or predecoded pixels fields")
    predecoded = "pixels" in columns
    dataset = dataset.rename_columns({"pixels" if predecoded else "png": "image", "cls": "label"})
    if shuffle_buffer:
        dataset = dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)
    return dataset.map(_prepare_sample, fn_kwargs={"transform": transform, "predecoded": predecoded})
