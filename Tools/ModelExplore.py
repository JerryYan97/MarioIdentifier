from pathlib import Path

import torch
import torchvision.models as models

# Path to the saved model
model_path = Path(__file__).resolve().parent.parent / 'models' / 'vgg19.pth'

# Create the VGG19 model architecture
vgg19 = models.vgg19()

# Load the saved weights
if os.path.exists(model_path):
    state_dict = torch.load(model_path)
    vgg19.load_state_dict(state_dict)
    print(f"Model loaded from: {model_path}\n")
else:
    print(f"Model file not found at: {model_path}")
    exit(1)

# Print the model architecture
print("=" * 80)
print("VGG19 Neural Network Architecture")
print("=" * 80)
print(vgg19)

# Optional: Print layer-by-layer details
print("\n" + "=" * 80)
print("VGG19 Features (Convolutional Layers)")
print("=" * 80)
print(vgg19.features)

print("\n" + "=" * 80)
print("VGG19 Classifier (Fully Connected Layers)")
print("=" * 80)
print(vgg19.classifier)

# Print total number of parameters
total_params = sum(p.numel() for p in vgg19.parameters())
trainable_params = sum(p.numel() for p in vgg19.parameters() if p.requires_grad)
print(f"\nTotal Parameters: {total_params:,}")
print(f"Trainable Parameters: {trainable_params:,}")
