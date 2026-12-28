import argparse
import os
import signal
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from MarioC import MarioC
from WebDatasetLoader import load_local_dataset


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "models" / "marioc_current.pth"
DEFAULT_DATA_DIR = ROOT / "data" / "webdataset"


def initialize_worker(_worker_id: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def make_loader(dataset, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        worker_init_fn=initialize_worker,
    )


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    loss_sum = 0.0
    count = correct = true_positive = false_positive = false_negative = 0
    false_negative_paths = []
    false_positive_paths = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device=device, dtype=torch.float32).reshape(-1)
            logits = model(images).reshape(-1)
            loss_sum += loss_fn(logits, labels).item()

            predictions = logits >= 0
            positive = labels == 1
            count += labels.numel()
            correct += (predictions == positive).sum().item()
            true_positive += (predictions & positive).sum().item()
            false_positive += (predictions & ~positive).sum().item()
            false_negative += (~predictions & positive).sum().item()

            paths = batch.get("json", {}).get("path")
            if paths is not None:
                for path, predicted, is_positive in zip(paths, predictions.cpu(), positive.cpu()):
                    relative_path = str(path)
                    if predicted.item() and not is_positive.item():
                        false_positive_paths.append(relative_path)
                    elif not predicted.item() and is_positive.item():
                        false_negative_paths.append(relative_path)

    if count == 0:
        raise ValueError("Evaluation dataset is empty")

    return {
        "loss": loss_sum / count,
        "accuracy": correct / count,
        "precision": (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        ),
        "recall": (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        ),
        "false_negative_paths": false_negative_paths,
        "false_positive_paths": false_positive_paths,
    }


def print_results(metrics: dict) -> None:
    print(f"loss={metrics['loss']:.4f}")
    print(f"accuracy={metrics['accuracy']:.4f}")
    print(f"precision={metrics['precision']:.4f}")
    print(f"recall={metrics['recall']:.4f}")
    print("\nFalse negatives:")
    if metrics["false_negative_paths"]:
        for path in metrics["false_negative_paths"]:
            print(path)
    else:
        print("(none)")
    print("\nFalse positives:")
    if metrics["false_positive_paths"]:
        for path in metrics["false_positive_paths"]:
            print(path)
    else:
        print("(none)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate MarioC on a WebDataset split.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "weights",
        nargs="?",
        type=Path,
        help="MarioC model weights (default: models\\marioc_current.pth).",
    )
    parser.add_argument(
        "--weights",
        "--model-weights",
        dest="weights_option",
        type=Path,
        help="Alternative option for the MarioC model weights.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="WebDataset shard directory.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test"),
        default="test",
        help="Dataset split to evaluate (default: test).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--num-workers",
        type=int,
        help="Data loader worker processes (default: half of logical CPUs; 0 loads in the main process).",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        help="Evaluation device (default: CUDA when available).",
    )
    args = parser.parse_args()

    if args.weights is not None and args.weights_option is not None:
        parser.error("provide the weights path either positionally or with --weights, not both")
    weights_path = (args.weights_option or args.weights or DEFAULT_WEIGHTS).resolve()
    data_dir = args.data_dir.resolve()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    num_workers = (
        max(1, (os.cpu_count() or 1) // 2)
        if args.num_workers is None
        else args.num_workers
    )
    if num_workers < 0:
        parser.error("num workers cannot be negative")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    device_name = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but CUDA is not available")
    device = torch.device(device_name)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    dataset = load_local_dataset(data_dir, args.split, transform=transform)
    loader = make_loader(dataset, args.batch_size, num_workers)

    model = MarioC(init_weights=False)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.to(device)
    metrics = evaluate(model, loader, device)

    print(f"Weights: {weights_path}")
    print(f"Split: {args.split}")
    print(f"Device: {device_name}")
    print_results(metrics)


if __name__ == "__main__":
    main()
