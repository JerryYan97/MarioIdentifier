from pathlib import Path

import torch
import torchvision.models as models

# Create a directory to store the model if it doesn't exist
model_dir = Path(__file__).resolve().parent.parent / 'models'
model_dir.mkdir(parents=True, exist_ok=True)

# Download and load the pre-trained VGG19 model
print("Downloading VGG19 model...")
vgg19 = models.vgg19(weights=models.VGG19_Weights.DEFAULT)

# Save the model
model_path = model_dir / 'vgg19.pth'
torch.save(vgg19.state_dict(), model_path)
print(f"Model saved to: {model_path}")

# Optional: Also save the entire model (not just weights)
# torch.save(vgg19, os.path.join(model_dir, 'vgg19_full.pth'))

print("Done!")
