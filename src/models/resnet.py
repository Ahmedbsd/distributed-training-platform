import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

FOOD101_NUM_CLASSES = 101


def build_resnet50(
    num_classes: int = FOOD101_NUM_CLASSES,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """ResNet-50 with its final layer replaced by a `num_classes`-way classifier."""
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    if freeze_backbone:
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("fc.")
    return model


def download_pretrained_weights() -> None:
    """Fetch ImageNet weights into the torch hub cache before workers start."""
    ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=False)


def set_frozen_batchnorm_eval(model: nn.Module) -> None:
    """Keep running statistics fixed in BatchNorm layers whose parameters are frozen."""
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not any(
            p.requires_grad for p in module.parameters()
        ):
            module.eval()


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def param_checksum(model: nn.Module) -> torch.Tensor:
    with torch.no_grad():
        return torch.stack([p.detach().double().sum() for p in model.parameters()]).sum()
