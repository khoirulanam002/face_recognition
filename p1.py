import torch
import torch.nn as nn

class SimpleBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), 
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), 
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((7, 7)) # Fixed feature size
        )

    def forward(self, x): 
        return self.conv(x)


class DetectionHead(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256), 
            nn.ReLU(),
            nn.Linear(256, 4 + num_classes) # 4 for BBox, N for Class
        )

    def forward(self, x): 
        return self.fc(x)

# Menggabungkan keduanya
backbone = SimpleBackbone()
head = DetectionHead(num_classes=20)
model = nn.Sequential(backbone, head)
import torchvision.models as models
import timm
# 1. Torchvision: Standar dan andal
resnet50 = models.resnet50(weights="DEFAULT")

# Menghapus classification head untuk digunakan sebagai backbone
backbone_tv = nn.Sequential(*list(resnet50.children())[:-2])

# 2. TIMM (PyTorch Image Models): Banyak sekali model SOTA
# 'features_only=True' otomatis mengembalikan feature maps dari berbagai stage
backbone_timm = timm.create_model('efficientnet_b0', pretrained=True, features_only=True)

# Uji coba forward pass untuk melihat dimensi feature maps
dummy_input = torch.randn(1, 3, 224, 224)
print(f"Timm features: {[f.shape for f in backbone_timm(dummy_input)]}")