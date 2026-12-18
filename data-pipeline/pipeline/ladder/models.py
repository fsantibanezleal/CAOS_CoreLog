"""The fine-tuned families of the ladder (SDD Method ladder L-3 to L-6), each as a backbone that returns the
penultimate feature ``f`` and a linear head that returns the logits.

Pretrained weights come from torchvision (ResNet-50) and timm (the others) and are cached in the models root
(``TORCH_HOME``, ``HF_HOME``); the ids below are the exact weights used and are written in every run's manifest.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Family:
    key: str
    ladder_id: str
    name: str
    weights: str
    lora: bool = False


FAMILIES = {
    "resnet50": Family("resnet50", "L-3", "ResNet-50", "torchvision ResNet50_Weights.IMAGENET1K_V2"),
    "convnext_tiny": Family("convnext_tiny", "L-4", "ConvNeXt-Tiny", "timm convnext_tiny.fb_in1k"),
    "dinov2_vits14_lora": Family("dinov2_vits14_lora", "L-5", "DINOv2 ViT-S/14 with LoRA",
                                 "timm vit_small_patch14_dinov2.lvd142m", lora=True),
    "mobilenetv3_large": Family("mobilenetv3_large", "L-6", "MobileNetV3-Large",
                                "timm mobilenetv3_large_100.ra_in1k"),
    "efficientnet_b0": Family("efficientnet_b0", "L-6", "EfficientNet-B0", "timm efficientnet_b0.ra_in1k"),
}
LORA = {"r": 8, "alpha": 16, "dropout": 0.1, "target_modules": ["qkv", "proj"]}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # every family here was trained with these statistics


class Net(nn.Module):
    def __init__(self, backbone: nn.Module, dim: int, n_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(dim, n_classes)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: float in [0, 1], [N, 3, 224, 224]. Returns (logits [N, C], f [N, D])."""
        f = self.backbone((x - self.mean) / self.std)
        return self.head(f), f


def backbone(key: str) -> tuple[nn.Module, int]:
    """A pretrained backbone that returns its pooled penultimate feature, and that feature's size."""
    if key == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50
        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Identity()
        return m, 2048
    import timm
    name = FAMILIES[key].weights.split(" ", 1)[1]
    kw = {"img_size": 224} if "dinov2" in name else {}
    m = timm.create_model(name, pretrained=True, num_classes=0, **kw)
    if key not in _DIMS:    # the pooled output's size (MobileNetV3's conv head makes it differ from num_features)
        side = 224 if "dinov2" in name else 64     # probed once per process: a CPU forward pass is slow under load
        with torch.no_grad():
            _DIMS[key] = int(m.eval()(torch.zeros(1, 3, side, side)).shape[1])
    return m.train(), _DIMS[key]


_DIMS: dict[str, int] = {}


def build(key: str, n_classes: int) -> Net:
    fam = FAMILIES[key]
    bb, dim = backbone(key)
    if fam.lora:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=LORA["r"], lora_alpha=LORA["alpha"], lora_dropout=LORA["dropout"],
                         target_modules=LORA["target_modules"])
        bb = get_peft_model(bb, cfg)
    return Net(bb, dim, n_classes)


def frozen_backbone(key: str) -> tuple[nn.Module, int]:
    """The backbone with frozen ImageNet or DINOv2 weights, for linear probes and feature extraction."""
    bb, dim = backbone(key)
    for p in bb.parameters():
        p.requires_grad_(False)
    return bb.eval(), dim
