"""
baseline_cnn.py
===============
Baseline CNN — nhân bản kiến trúc từ paper [15] (Section 3.1).

Kiến trúc (5 Conv blocks, single grayscale input):
    Input (1, 50, 50)
    → [Conv(64)  → Dropout → BN → ReLU]                  # Block 1: không có MaxPool
    → [Conv(128)  → Dropout → BN → ReLU → MaxPool(2×2)]   # Block 2
    → [Conv(512) → Dropout → BN → ReLU → MaxPool(2×2)]   # Block 3
    → [Conv(64) → Dropout → BN → ReLU → MaxPool(2×2)]   # Block 4
    → [Conv(32) → Dropout → BN → ReLU → MaxPool(2×2)]   # Block 5
    → Flatten
    → FC(288) → Dropout
    → FC(num_classes)

Hyperparameters tốt nhất (Table 3 trong paper):
    dropout_prob = 0.2
    learning_rate = 0.0005 (Adam)

Kết quả paper:
    - Small dataset: 99.34% validation accuracy
    - Large dataset: 98.25% validation accuracy
"""

from typing import List

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Conv block: Conv2d → Dropout2d → BatchNorm2d → ReLU → [MaxPool2d].

    Thứ tự Dropout → BN → ReLU.
    MaxPool chỉ áp dụng từ block 2 trở đi.

    Args:
        in_channels (int): Số input channels.
        out_channels (int): Số output channels (filters).
        kernel_size (int): Kích thước filter. Default 3.
        padding (int): Padding. Default 1 (same padding).
        dropout_prob (float): Xác suất dropout. Default 0.2.
        use_pool (bool): Có thêm MaxPool(2×2) không. Default True.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
        dropout_prob: float = 0.3,
        use_pool: bool = True,
    ):
        super().__init__()

        layers: List[nn.Module] = [
            nn.Conv2d(
                in_channels, out_channels, kernel_size=kernel_size, padding=padding
            ),
            nn.Dropout2d(p=dropout_prob),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]

        if use_pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# =============================================================================
# Baseline CNN
# =============================================================================


class BaselineCNN(nn.Module):
    """
    5-layer CNN, single grayscale input channel.

    Dùng làm backbone cho cả BaselineCNN standalone và
    grayscale branch trong CompleteModel.

    Args:
        num_classes (int): Số lớp phân loại. Default 24.
        input_channels (int): Số channels input. Default 1 (grayscale).
        input_size (tuple): Kích thước spatial (H, W). Default (50, 50).
        dropout_prob (float): Dropout probability. Default 0.2 (best từ Table 3).
        include_classifier (bool): Có gắn classification head không.
            - True  → dùng làm standalone model
            - False → dùng làm encoder branch trong CompleteModel
    """

    CHANNEL_CONFIG = [64, 128, 512, 64, 32]

    def __init__(
        self,
        num_classes: int = 24,
        input_channels: int = 1,
        input_size: tuple = (50, 50),
        dropout_prob: float = 0.2,
        include_classifier: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.input_channels = input_channels
        self.input_size = input_size
        self.dropout_prob = dropout_prob
        self.include_classifier = include_classifier

        channels = self.CHANNEL_CONFIG
        self.features = nn.Sequential(
            # Block 1: KHÔNG có MaxPool (theo paper)
            ConvBlock(
                input_channels, channels[0], dropout_prob=dropout_prob, use_pool=False
            ),
            # Block 2–5: Có MaxPool(2×2)
            ConvBlock(
                channels[0], channels[1], dropout_prob=dropout_prob, use_pool=True
            ),
            ConvBlock(
                channels[1], channels[2], dropout_prob=dropout_prob, use_pool=True
            ),
            ConvBlock(
                channels[2], channels[3], dropout_prob=dropout_prob, use_pool=True
            ),
            ConvBlock(
                channels[3], channels[4], dropout_prob=dropout_prob, use_pool=True
            ),
        )

        # Tính flatten size tự động
        self.flatten_size = self._get_flatten_size()

        # ── Classification Head: FC → Dropout → FC ────────────────────────
        # Chỉ gắn khi dùng standalone (include_classifier=True)
        if include_classifier:
            self.classifier = nn.Sequential(
                nn.Linear(self.flatten_size, 288),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout_prob),
                nn.Linear(288, num_classes),
            )

    def _get_flatten_size(self) -> int:
        """Tính kích thước flatten bằng cách forward dummy tensor."""
        with torch.no_grad():
            dummy = torch.zeros(1, self.input_channels, *self.input_size)
            out = self.features(dummy)
            return int(out.numel())

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Chỉ chạy feature extractor, trả về flatten vector.
        Dùng khi BaselineCNN là branch trong CompleteModel.

        Returns:
            Tensor shape (B, flatten_size)
        """
        x = self.features(x)
        return x.flatten(start_dim=1)

    def forward(self, grayscale: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Forward pass.

        Args:
            grayscale: Tensor shape (B, 1, 50, 50).
            **kwargs: Bỏ qua các args thừa.

        Returns:
            logits: Tensor shape (B, num_classes)  [nếu include_classifier=True]
            features: Tensor shape (B, flatten_size) [nếu include_classifier=False]
        """
        features = self.forward_features(grayscale)

        if self.include_classifier:
            return self.classifier(features)
        return features

    def __repr__(self) -> str:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        mode = "standalone" if self.include_classifier else "encoder-branch"
        return (
            f"BaselineCNN(\n"
            f"  mode={mode}\n"
            f"  channels={self.CHANNEL_CONFIG}\n"
            f"  dropout={self.dropout_prob}\n"
            f"  flatten_size={self.flatten_size}\n"
            f"  num_classes={self.num_classes}\n"
            f"  total_params={total:,}\n"
            f"  trainable_params={trainable:,}\n"
            f")"
        )
