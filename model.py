from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class ResidualBlock(nn.Module):
    """Basic residual block with optional projection shortcut."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        out = self.relu(out)
        return out


class BottleneckResidualBlock(nn.Module):
    """Light ResNet-style bottleneck block for the stronger custom model."""

    expansion = 2

    def __init__(self, in_channels: int, mid_channels: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        out_channels = mid_channels * self.expansion

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                mid_channels,
                mid_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.activation = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.block(x) + self.shortcut(x))


class ResidualCNN(nn.Module):
    """Custom residual CNN for multiclass character classification."""

    def __init__(self, num_classes: int):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.stage1 = self._make_stage(32, 32, num_blocks=2, stride=1)
        self.stage2 = self._make_stage(32, 64, num_blocks=2, stride=2)
        self.stage3 = self._make_stage(64, 128, num_blocks=2, stride=2)
        self.stage4 = self._make_stage(128, 256, num_blocks=2, stride=2)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

        self._init_weights()

    @staticmethod
    def _make_stage(
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        blocks = [ResidualBlock(in_channels, out_channels, stride=stride)]
        for _ in range(1, num_blocks):
            blocks.append(ResidualBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*blocks)

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.classifier(x)
        return x


class ImprovedResidualCNN(nn.Module):
    """A stronger but still practical custom residual CNN for 150 Pokemon classes."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )

        self.stage1 = self._make_stage(64, 48, num_blocks=2, stride=1, dropout=0.05)
        self.stage2 = self._make_stage(96, 80, num_blocks=2, stride=2, dropout=0.08)
        self.stage3 = self._make_stage(160, 128, num_blocks=3, stride=2, dropout=0.10)
        self.stage4 = self._make_stage(256, 192, num_blocks=3, stride=2, dropout=0.12)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(384),
            nn.Dropout(0.35),
            nn.Linear(384, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )

        self._init_weights()

    @staticmethod
    def _make_stage(
        in_channels: int,
        mid_channels: int,
        num_blocks: int,
        stride: int,
        dropout: float,
    ) -> nn.Sequential:
        blocks = [BottleneckResidualBlock(in_channels, mid_channels, stride=stride, dropout=dropout)]
        out_channels = mid_channels * BottleneckResidualBlock.expansion
        for _ in range(1, num_blocks):
            blocks.append(BottleneckResidualBlock(out_channels, mid_channels, stride=1, dropout=dropout))
        return nn.Sequential(*blocks)

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x


def _set_trainable(model: nn.Module, trainable: bool) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = trainable


def apply_finetune_mode(model: nn.Module, model_name: str, finetune_mode: str) -> None:
    if finetune_mode == "finetune":
        _set_trainable(model, True)
        return
    if finetune_mode != "freeze_backbone":
        raise ValueError("finetune_mode must be 'finetune' or 'freeze_backbone'")

    _set_trainable(model, False)
    if model_name == "resnet50":
        _set_trainable(model.fc, True)
    elif model_name in {"efficientnet_b0", "efficientnet_b1"}:
        _set_trainable(model.classifier, True)
    elif model_name == "convnext_tiny":
        _set_trainable(model.classifier, True)
    else:
        _set_trainable(model, True)


def _build_resnet50(num_classes: int, pretrained: bool, finetune_mode: str) -> nn.Module:
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    apply_finetune_mode(model, "resnet50", finetune_mode)
    return model


def _build_efficientnet_b0(num_classes: int, pretrained: bool, finetune_mode: str) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    apply_finetune_mode(model, "efficientnet_b0", finetune_mode)
    return model


def _build_efficientnet_b1(num_classes: int, pretrained: bool, finetune_mode: str) -> nn.Module:
    weights = models.EfficientNet_B1_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b1(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    apply_finetune_mode(model, "efficientnet_b1", finetune_mode)
    return model


def _build_convnext_tiny(num_classes: int, pretrained: bool, finetune_mode: str) -> nn.Module:
    weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    model = models.convnext_tiny(weights=weights)

    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, num_classes)
    apply_finetune_mode(model, "convnext_tiny", finetune_mode)
    return model


def build_model(
    num_classes: int,
    model_name: str = "custom_residual_cnn",
    pretrained: bool = True,
    finetune_mode: str = "finetune",
) -> nn.Module:
    if finetune_mode not in {"finetune", "freeze_backbone"}:
        raise ValueError("finetune_mode must be 'finetune' or 'freeze_backbone'")

    if model_name == "custom_residual_cnn":
        return ResidualCNN(num_classes=num_classes)
    if model_name == "improved_custom_residual_cnn":
        return ImprovedResidualCNN(num_classes=num_classes)
    if model_name == "resnet50":
        return _build_resnet50(num_classes, pretrained, finetune_mode)
    if model_name == "efficientnet_b0":
        return _build_efficientnet_b0(num_classes, pretrained, finetune_mode)
    if model_name == "efficientnet_b1":
        return _build_efficientnet_b1(num_classes, pretrained, finetune_mode)
    if model_name == "convnext_tiny":
        return _build_convnext_tiny(num_classes, pretrained, finetune_mode)

    raise ValueError(f"Unknown model_name: {model_name}")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total_params, trainable_params
