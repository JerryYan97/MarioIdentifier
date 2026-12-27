import argparse
import os
import re
import signal
import tempfile
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from MarioC import MarioC
from WebDatasetLoader import load_local_dataset

ROOT = Path(__file__).resolve().parent


def atomic_save(value, path: Path) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def create_run_directory(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    versions = (
        int(match.group(1))
        for path in root.iterdir()
        if (match := re.fullmatch(r"v(\d+)", path.name))
    )
    version = max(versions, default=0) + 1
    while True:
        path = root / f"v{version:03d}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            version += 1


def dataset_files(directory: Path) -> list[dict]:
    result = []
    for split in ("train", "validation"):
        files = sorted(directory.glob(f"{split}-*.tar"))
        if not files:
            raise FileNotFoundError(f"No {split} shards found in {directory}")
        for path in files:
            stat = path.stat()
            result.append({"name": path.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    return result


def checkpoint(state: dict, model: nn.Module, optimizer: torch.optim.Optimizer, path: Path) -> None:
    state["model"] = model.state_dict()
    state["optimizer"] = optimizer.state_dict()
    state["torch_rng"] = torch.get_rng_state()
    state["cuda_rng"] = torch.cuda.get_rng_state_all() if state["config"]["device"] == "cuda" else []
    atomic_save(state, path)


def initialize_worker(_worker_id: int) -> None:
    # Let the training process handle Ctrl+C and checkpoint at a safe boundary.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def make_loader(dataset, batch_size: int, seed: int, num_workers: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, num_workers=num_workers,
        generator=generator, worker_init_fn=initialize_worker,
    )


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, stopped) -> dict | None:
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    loss_sum = 0.0
    count = correct = true_positive = false_positive = false_negative = 0
    with torch.no_grad():
        for batch in loader:
            if stopped():
                return None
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
    if stopped():
        return None
    if count == 0:
        raise ValueError("Validation dataset is empty")
    return {
        "loss": loss_sum / count,
        "accuracy": correct / count,
        "precision": true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0,
        "recall": true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0,
    }


class TrainingProfiler:
    def __init__(self, enabled: bool, device: torch.device) -> None:
        self.enabled = enabled
        self.device = device
        self.started = perf_counter()
        self.times: dict[str, float] = {}

    @contextmanager
    def section(self, name: str, *, cuda: bool = False):
        if not self.enabled:
            yield
            return
        if cuda and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = perf_counter()
        try:
            yield
        finally:
            if cuda and self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.times[name] = self.times.get(name, 0.0) + perf_counter() - started

    def report(self, label: str) -> None:
        if not self.enabled:
            return
        elapsed = perf_counter() - self.started
        print(f"\nTraining profile ({label}, cumulative): {elapsed:.3f}s wall time", flush=True)
        for name, duration in sorted(self.times.items(), key=lambda item: item[1], reverse=True):
            print(f"  {name}: {duration:.3f}s ({duration / elapsed * 100:.1f}%)", flush=True)
        print(f"  Other / profiling overhead: {max(0.0, elapsed - sum(self.times.values())):.3f}s", flush=True)


def train(
    state: dict, model: nn.Module, optimizer: torch.optim.Optimizer, run_dir: Path, stopped, *,
    profile: bool = False,
) -> bool:
    profiler = TrainingProfiler(profile, torch.device(state["config"]["device"]))
    try:
        return _train(state, model, optimizer, run_dir, stopped, profiler)
    finally:
        profiler.report("finished or stopped")


def _train(
    state: dict, model: nn.Module, optimizer: torch.optim.Optimizer, run_dir: Path, stopped,
    profiler: TrainingProfiler,
) -> bool:
    config = state["config"]
    device = torch.device(config["device"])
    with profiler.section("Dataset setup"):
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        train_data = load_local_dataset(
            Path(config["data_dir"]), "train", transform=transform,
            shuffle_buffer=config["shuffle_buffer"], seed=config["seed"],
        )
        validation_data = load_local_dataset(Path(config["data_dir"]), "validation", transform=transform)
    loss_fn = nn.BCEWithLogitsLoss()
    latest = run_dir / "latest.pth"
    profiled_batches = 0
    with profiler.section("Checkpoint saving", cuda=True):
        checkpoint(state, model, optimizer, latest)

    while state["epoch"] < config["epochs"]:
        epoch = state["epoch"]
        with profiler.section("Loader setup"):
            train_data.set_epoch(epoch)
            loader = make_loader(train_data, config["batch_size"], config["seed"] + epoch, config.get("num_workers", 0))
            iterator = iter(loader)
        for _ in range(state["batches"]):
            if stopped():
                with profiler.section("Checkpoint saving", cuda=True):
                    checkpoint(state, model, optimizer, latest)
                return False
            try:
                with profiler.section("Resume replay"):
                    next(iterator)
            except StopIteration as exc:
                raise RuntimeError("Dataset ended before the saved batch; cannot resume") from exc

        model.train()
        while True:
            with profiler.section("Data wait"):
                try:
                    batch = next(iterator)
                except StopIteration:
                    break
            if stopped():
                with profiler.section("Checkpoint saving", cuda=True):
                    checkpoint(state, model, optimizer, latest)
                return False
            with profiler.section("Device transfer", cuda=True):
                images = batch["image"].to(device)
                labels = batch["label"].to(device=device, dtype=torch.float32).reshape(-1)
            with profiler.section("Forward and loss", cuda=True):
                optimizer.zero_grad(set_to_none=True)
                logits = model(images).reshape(-1)
                loss = loss_fn(logits, labels)
            with profiler.section("Backward", cuda=True):
                loss.backward()
            with profiler.section("Optimizer step", cuda=True):
                optimizer.step()
            with profiler.section("Training metrics", cuda=True):
                count = labels.numel()
                state["train_loss_sum"] += loss.item() * count
                state["train_count"] += count
                state["batches"] += 1
                profiled_batches += 1
            if stopped() or state["batches"] % config["save_every"] == 0:
                with profiler.section("Checkpoint saving", cuda=True):
                    checkpoint(state, model, optimizer, latest)
                if stopped():
                    return False
            if profiler.enabled and (profiled_batches == 1 or profiled_batches % 100 == 0):
                profiler.report(f"epoch {epoch + 1}, batch {state['batches']}")

        if state["train_count"] == 0:
            raise ValueError("Training dataset is empty")
        with profiler.section("Validation (loading and compute)", cuda=True):
            validation = evaluate(
                model, make_loader(validation_data, config["batch_size"], config["seed"], config.get("num_workers", 0)),
                device, stopped,
            )
        if validation is None:
            with profiler.section("Checkpoint saving", cuda=True):
                checkpoint(state, model, optimizer, latest)
            return False
        metrics = {"epoch": epoch + 1, "train_loss": state["train_loss_sum"] / state["train_count"], **validation}
        if state["best_loss"] is None or validation["loss"] < state["best_loss"]:
            with profiler.section("Checkpoint saving", cuda=True):
                atomic_save(model.state_dict(), run_dir / "best.pth")
            state["best_loss"] = validation["loss"]
        state["history"].append(metrics)
        print(
            f"Epoch {metrics['epoch']}/{config['epochs']}: "
            f"train_loss={metrics['train_loss']:.4f} validation_loss={metrics['loss']:.4f} "
            f"accuracy={metrics['accuracy']:.4f} precision={metrics['precision']:.4f} "
            f"recall={metrics['recall']:.4f}", flush=True,
        )
        state.update(epoch=epoch + 1, batches=0, train_loss_sum=0.0, train_count=0)
        with profiler.section("Checkpoint saving", cuda=True):
            checkpoint(state, model, optimizer, latest)
        profiler.report(f"epoch {epoch + 1} complete")
        if stopped():
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MarioC with versioned, resumable checkpoints.")
    parser.add_argument("--resume", type=Path, help="Resume a run directory using its latest.pth.")
    parser.add_argument("--data-dir", type=Path, help="WebDataset shard directory.")
    parser.add_argument("--initial-weights", type=Path, help="Initial MarioC state dictionary.")
    parser.add_argument("--runs-dir", type=Path, help="Parent directory for versioned runs.")
    parser.add_argument("--epochs", type=int, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, help="Training and validation batch size.")
    parser.add_argument(
        "--num-workers", type=int,
        help="Data loader worker processes (default: half of logical CPUs; 0 loads in the main process).",
    )
    parser.add_argument("--learning-rate", type=float, help="Adam learning rate.")
    parser.add_argument("--shuffle-buffer", type=int, help="Streaming shuffle buffer size; 0 disables shuffle.")
    parser.add_argument("--seed", type=int, help="Random seed.")
    parser.add_argument("--save-every", type=int, help="Save a checkpoint every N training batches.")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Training device (default: auto).")
    parser.add_argument("--profile", action="store_true", help="Print cumulative training time breakdowns.")
    args = parser.parse_args()

    print("CUDA available:", torch.cuda.is_available())

    training_options = (
        "data_dir", "initial_weights", "runs_dir", "epochs", "batch_size", "num_workers",
        "learning_rate", "shuffle_buffer", "seed", "save_every", "device",
    )
    if args.resume:
        if any(getattr(args, name) is not None for name in training_options):
            parser.error("--resume uses the saved configuration; do not combine it with training options")
        run_dir = args.resume.resolve()
        state = torch.load(run_dir / "latest.pth", map_location="cpu", weights_only=True)
        config = state["config"]
        if dataset_files(Path(config["data_dir"])) != state["dataset_files"]:
            raise RuntimeError("Dataset shards changed since this run started; refusing to resume")
    else:
        config = {
            "data_dir": str((args.data_dir or ROOT / "data" / "webdataset").resolve()),
            "epochs": 10 if args.epochs is None else args.epochs,
            "batch_size": 4 if args.batch_size is None else args.batch_size,
            "num_workers": max(1, (os.cpu_count() or 1) // 2) if args.num_workers is None else args.num_workers,
            "learning_rate": 0.001 if args.learning_rate is None else args.learning_rate,
            "shuffle_buffer": 1000 if args.shuffle_buffer is None else args.shuffle_buffer,
            "seed": 42 if args.seed is None else args.seed,
            "save_every": 100 if args.save_every is None else args.save_every,
            "device": args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
            "initial_weights": str((args.initial_weights or ROOT / "models" / "marioc_initial.pth").resolve()),
        }
        if config["epochs"] < 1 or config["batch_size"] < 1 or config["save_every"] < 1:
            parser.error("epochs, batch size and save interval must be positive")
        if config["num_workers"] < 0:
            parser.error("num workers cannot be negative")
        if not 0 < config["learning_rate"] < float("inf") or config["shuffle_buffer"] < 0:
            parser.error("learning rate must be finite and positive; shuffle buffer cannot be negative")
        if not 0 <= config["seed"] < 2**32:
            parser.error("seed must be between 0 and 2**32 - 1")
        files = dataset_files(Path(config["data_dir"]))
        if not Path(config["initial_weights"]).is_file():
            raise FileNotFoundError(f"Initial weights not found: {config['initial_weights']}")
        state = {
            "config": config, "dataset_files": files, "epoch": 0, "batches": 0,
            "train_loss_sum": 0.0, "train_count": 0, "best_loss": None, "history": [],
        }

    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("This run requires CUDA, but CUDA is not available")
    torch.manual_seed(config["seed"])
    model = MarioC(init_weights=False)
    if args.resume:
        model.load_state_dict(state["model"])
    else:
        model.load_state_dict(torch.load(config["initial_weights"], map_location="cpu", weights_only=True))
    model.FreezeFeatures()
    model.to(torch.device(config["device"]))
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=config["learning_rate"])
    if args.resume:
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        if config["device"] == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    else:
        run_dir = create_run_directory((args.runs_dir or ROOT / "models" / "runs").resolve())

    interrupted = False

    def request_stop(_signum, _frame) -> None:
        nonlocal interrupted
        if not interrupted:
            print("\nStopping at the next safe point; saving checkpoint...", flush=True)
        interrupted = True

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        print(
            f"Run: {run_dir} (device: {config['device']}, data workers: {config.get('num_workers', 0)})",
            flush=True,
        )
        completed = train(state, model, optimizer, run_dir, lambda: interrupted, profile=args.profile)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    print("Training complete." if completed else f"Interrupted. Resume with --resume \"{run_dir}\"")


if __name__ == "__main__":
    main()