from pathlib import Path

from datasets import load_dataset

output = Path(__file__).resolve().parent.parent / "data" / "ImageNetNotMario"
output.mkdir(parents=True, exist_ok=False)

images = load_dataset(
    "ILSVRC/imagenet-1k",
    split="train",
    streaming=True,
).shuffle(seed=42, buffer_size=1000)

print(f"Saving images to {output}")

# Note: It's very slow to get the 50K downloaded in one shot. I should consider using smaller batches.
for i, example in enumerate(images.take(50_000), start=1):
    example["image"].convert("RGB").save(output / f"{i:05d}.jpg")
    if i % 1000 == 0:
        print(f"Saved {i:,} images")

print(f"Images saved to {output}")