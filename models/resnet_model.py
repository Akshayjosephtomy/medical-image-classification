import torch
import torch.nn as nn
from torchvision import models
import logging

logger = logging.getLogger(__name__)


class ResNet50Classifier(nn.Module):
    """
    ResNet-50 transfer learning model for medical image classification.

    The ImageNet backbone is kept intact; only the final classification
    head is replaced with a custom two-layer MLP + dropout.
    """

    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.5,
        num_features: int = 256,
    ):
        super().__init__()

        weights = (
            models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        )
        backbone = models.resnet50(weights=weights)
        if pretrained:
            logger.info("ResNet50: using IMAGENET1K_V2 pretrained weights")

        # ── Expose individual layer groups for Grad-CAM access ──────────
        self.layer0 = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool

        if freeze_backbone:
            self._freeze_backbone()
            logger.info("ResNet50: backbone frozen")

        # ── Custom classification head ───────────────────────────────────
        in_features = backbone.fc.in_features          # 2048
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_features),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),
            nn.Linear(num_features, num_classes),
        )
        self._init_classifier()

    # ------------------------------------------------------------------
    def _freeze_backbone(self) -> None:
        for layer in (
            self.layer0, self.layer1,
            self.layer2, self.layer3, self.layer4,
        ):
            for p in layer.parameters():
                p.requires_grad = False

    def _init_classifier(self) -> None:
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.constant_(m.bias, 0)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    # ------------------------------------------------------------------
    def get_layer4(self) -> nn.Module:
        """Target layer used by Grad-CAM."""
        return self.layer4

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the 2048-d feature vector (before classification)."""
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


# ──────────────────────────────────────────────────────────────────────────────

def get_model(
    architecture: str = "resnet50",
    num_classes: int = 2,
    pretrained: bool = True,
    **kwargs,
) -> nn.Module:
    """
    Factory that returns the requested model architecture.

    Args:
        architecture: ``"resnet50"`` or ``"custom_cnn"``
        num_classes:  Number of output classes
        pretrained:   Use ImageNet pretrained weights (ResNet only)
        **kwargs:     Forwarded to the model constructor
    """
    if architecture == "resnet50":
        return ResNet50Classifier(
            num_classes=num_classes,
            pretrained=pretrained,
            **kwargs,
        )
    elif architecture == "custom_cnn":
        from .cnn_model import CustomCNN
        return CustomCNN(num_classes=num_classes, **kwargs)
    else:
        raise ValueError(f"Unknown architecture: '{architecture}'")
