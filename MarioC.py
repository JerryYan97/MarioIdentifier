from pathlib import Path
from pyexpat import model

import torch
from torch import nn

class MarioC(nn.Module):
    def __init__(self, init_weights: bool = True, dropout: float = 0.5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, 1),
        )
        if init_weights:
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0, 0.01)
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def LoadVGG19(self, weights_path: Path)->None:
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        state = {
            key: value
            for key, value in state_dict.items()
            if key not in {"classifier.6.weight", "classifier.6.bias"}
        }
        missing, unexpected = self.load_state_dict(state, strict=False)
        # Make sure the new final layer is the only thing not loaded.
        if set(missing) != {"classifier.6.weight", "classifier.6.bias"} or unexpected:
            raise RuntimeError(f"Missing: {missing}; unexpected: {unexpected}")

        for parameter in self.parameters():
            parameter.requires_grad = False
        for parameter in self.classifier[6].parameters():
            parameter.requires_grad = True

    def LoadMarioC(self, weights_path: Path)->None:
        state_dict = torch.load(weights_path, map_location="cpu")
        self.load_state_dict(state_dict)
        
    def SaveMarioC(self, weights_path: Path)->None:
        torch.save(self.state_dict(), weights_path)

    def FreezeFeatures(self)->None:
        self.requires_grad_(True)
        # Freeze all layers.
        # self.requires_grad_(False)

        # # Unfreeze the last 4 convolutional layers
        # conv_layers = [layer for layer in self.features if isinstance(layer, nn.Conv2d)]
        # for layer in conv_layers[-4:]:
        #     layer.requires_grad_(True)

        # # Unfreeze the whole classifier:
        # self.classifier.requires_grad_(True)
        # self.classifier[6].requires_grad_(True)