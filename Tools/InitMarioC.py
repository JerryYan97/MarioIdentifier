import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from MarioC import MarioC


def main() -> None:
    model_dir = PROJECT_ROOT / "models"
    vgg_path = model_dir / "vgg19.pth"
    mario_path = model_dir / "marioc_initial.pth"

    if mario_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing model: {mario_path}")

    model = MarioC()
    model.LoadVGG19(vgg_path)
    model.SaveMarioC(mario_path)
    print(f"Initialized MarioC weights saved to: {mario_path}")


if __name__ == "__main__":
    main()