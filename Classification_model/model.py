"""
model.py
--------
ConvNeXt-Tiny model builder.
"""

import torch.nn as nn
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights


def build_model(num_classes: int) -> nn.Module:
    """
    Returns a ConvNeXt-Tiny model pre-trained on ImageNet-1K with the
    final linear layer replaced to output *num_classes* logits.
    """
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, num_classes)
    return model
