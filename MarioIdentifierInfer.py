import argparse
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import transforms

from MarioC import MarioC


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "models" / "marioc_current.pth"
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def predict_pil_image(model: nn.Module, source: Image.Image, device: torch.device) -> float:
    image = source.convert("RGB")
    image_tensor = IMAGE_TRANSFORM(image).unsqueeze(0).to(device)

    model.eval()
    with torch.inference_mode():
        logits = model(image_tensor).reshape(-1)
        if logits.numel() != 1:
            raise ValueError(f"Expected one model output for one image, got {logits.numel()}")
        return torch.sigmoid(logits[0]).item()


def predict_image(model: nn.Module, image_path: Path, device: torch.device) -> float:
    with Image.open(image_path) as source:
        return predict_pil_image(model, source, device)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify whether an image contains Mario.",
        allow_abbrev=False,
    )
    parser.add_argument("image", type=Path, help="Image file to classify.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help="MarioC model weights (default: models\\marioc_current.pth).",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        help="Inference device (default: CUDA when available).",
    )
    args = parser.parse_args()

    image_path = args.image.resolve()
    weights_path = args.weights.resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    device_name = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but CUDA is not available")
    device = torch.device(device_name)

    model = MarioC(init_weights=False)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.to(device)
    mario_probability = predict_image(model, image_path, device)
    result = "Mario" if mario_probability >= 0.5 else "Not Mario"

    print(result)
    print(f"Mario probability: {mario_probability:.4f}")


if __name__ == "__main__":
    main()
