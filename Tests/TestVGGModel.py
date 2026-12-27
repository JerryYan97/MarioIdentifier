import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import os
import glob
import json
from pathlib import Path
from urllib.request import urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load ImageNet class labels
print("Loading ImageNet class labels...")
url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
try:
    with urlopen(url) as response:
        imagenet_classes = [line.decode().strip() for line in response.readlines()]
except:
    print("Warning: Could not download ImageNet labels from URL")
    # Fallback: Generic class names
    imagenet_classes = [f"Class {i}" for i in range(1000)]

def get_class_name(class_id):
    """Get the human-readable class name for a given class ID"""
    if 0 <= class_id < len(imagenet_classes):
        return imagenet_classes[class_id]
    return f"Unknown (ID: {class_id})"

# Path to the saved model
model_path = PROJECT_ROOT / 'models' / 'vgg19.pth'

# Load the VGG19 model
print("Loading VGG19 model...")
vgg19 = models.vgg19()
state_dict = torch.load(model_path)
vgg19.load_state_dict(state_dict)
vgg19.eval()  # Set to evaluation mode (disables dropout, etc.)
print("Model loaded successfully!\n")

# Define image transforms (same as ImageNet training)
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

print("=" * 80)
print("TEST 1: Random Synthetic Data")
print("=" * 80)
# Test with random data (no dataset needed)
random_input = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    output = vgg19(random_input)

# Get predictions with class names
probabilities = torch.nn.functional.softmax(output, dim=1)
top_probs, top_classes = torch.topk(probabilities, 5)

print(f"Input shape: {random_input.shape}")
print(f"Output shape: {output.shape}")
print(f"\nTop 5 Predictions:")
for i, (prob, class_id) in enumerate(zip(top_probs[0], top_classes[0])):
    class_name = get_class_name(class_id.item())
    print(f"  {i+1}. {class_name} (ID: {class_id.item()}) - Confidence: {prob.item():.4f}")
print()

print("=" * 80)
print("TEST 2: Real Images from Mario Dataset")
print("=" * 80)
# Test with actual images from your data folder
mario_image_dir = PROJECT_ROOT / 'data' / 'MarioImagesRaw'
image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.webp', '*.avif']
image_paths = []

for ext in image_extensions:
    image_paths.extend(glob.glob(str(mario_image_dir / ext)))

if image_paths:
    print(f"Found {len(image_paths)} images. Testing first 3:\n")
    
    for i, image_path in enumerate(image_paths[:3]):
        try:
            # Load and preprocess image
            img = Image.open(image_path).convert('RGB')
            img_tensor = transform(img).unsqueeze(0)  # Add batch dimension
            
            # Inference
            with torch.no_grad():
                output = vgg19(img_tensor)
            
            # Get predictions
            probabilities = torch.nn.functional.softmax(output, dim=1)
            top_probs, top_classes = torch.topk(probabilities, 3)
            
            print(f"Image {i+1}: {os.path.basename(image_path)}")
            print(f"  Input shape: {img_tensor.shape}")
            for j, (prob, class_id) in enumerate(zip(top_probs[0], top_classes[0])):
                class_name = get_class_name(class_id.item())
                print(f"  Top {j+1}: {class_name} (ID: {class_id.item()}) - Confidence: {prob.item():.4f}")
            print()
        except Exception as e:
            print(f"Error processing {os.path.basename(image_path)}: {e}\n")
else:
    print("No images found in data/MarioImagesRaw folder\n")

print("=" * 80)
print("TEST 3: Performance Metrics")
print("=" * 80)
# Test inference speed
batch_size = 4
num_batches = 10

random_batch = torch.randn(batch_size, 3, 224, 224)

import time
start = time.time()
with torch.no_grad():
    for _ in range(num_batches):
        _ = vgg19(random_batch)
elapsed = time.time() - start

avg_time = (elapsed / num_batches) * 1000  # Convert to ms
throughput = (batch_size * num_batches) / elapsed

print(f"Batch size: {batch_size}")
print(f"Number of batches: {num_batches}")
print(f"Total time: {elapsed:.2f}s")
print(f"Average time per batch: {avg_time:.2f}ms")
print(f"Throughput: {throughput:.1f} images/sec")

print("\n" + "=" * 80)
print("Testing complete!")
print("=" * 80)
