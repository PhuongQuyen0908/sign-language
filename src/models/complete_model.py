"""
complete_model.py
=================
Complete Model — Dual-Input CNN (Section 3.3 trong paper).

Kiến trúc:
    ┌─────────────────────────────────┐   ┌──────────────────────────────────┐
    │   Grayscale Branch              │   │   Landmark Branch                │
    │   Input: (B, 1, 50, 50)         │   │   Input: (B, 63)                 │
    │                                 │   │   (21 landmarks × 3 coords)      │
    │   BaselineCNN encoder           │   │                                  │
    │   (5 Conv blocks, no head)      │   │   Reshape → (B, 1, 1, 63)        │
    │                                 │   │   Conv(50) + ReLU + BN + Pool    │
    │   → flatten → (B, flat_g)       │   │   Conv(25) + ReLU + BN + Pool    │
    └──────────────┬──────────────────┘   │   → flatten → (B, flat_l)        │
                   │                      └──────────────┬───────────────────┘
                   └──────────────────┬──────────────────┘
                                      ▼
                              Concatenate (B, flat_g + flat_l)
                                      ▼
                              FC(384) → ReLU → Dropout
                                      ▼
                              FC(num_classes)

Xử lý đặc biệt:
    - Nếu MediaPipe không detect được tay → landmark tensor = zeros
    - Landmark tensor vẫn được đưa qua Landmark Branch bình thường
    - Prediction dựa hoàn toàn vào Grayscale Branch trong trường hợp này

Kết quả paper:
    - Small dataset: 96.5% val, 96.8% test
    - Large dataset: 96.6% val, 96.42% test (final reported result)
"""

import torch
import torch.nn as nn

from src.models.baseline_cnn import BaselineCNN


# =============================================================================
# Landmark Branch — Shallow CNN
# =============================================================================


class LandmarkBranch(nn.Module):
    """
    Shallow CNN xử lý 21 hand landmark coordinates từ MediaPipe.

    Input: Tensor (B, 63) — 21 landmarks × (x, y, z)
    Pipeline:
        Reshape (B, 63) → (B, 1, 1, 63)
        Conv(50, k=3, p=1) → ReLU → BN → MaxPool(1×2)
        Conv(25, k=3, p=1) → ReLU → BN → MaxPool(1×2)
        Flatten → (B, flat_l)

    Ghi chú về reshape:
        Paper dùng shallow CNN cho landmark coordinates — interpret là
        1D conv dọc theo 63 features, reshape thành (B, 1, 1, 63) để
        dùng Conv2d với kernel (1×3), giống 1D conv nhưng dùng Conv2d API.

    Args:
        input_dim (int): Số landmark features. Default 63 (21×3).
    """

    def __init__(self, input_dim: int = 63):
        super().__init__()
        self.input_dim = input_dim

        self.conv_layers = nn.Sequential(
            # Layer 1: 1 → 50 channels
            nn.Conv2d(1, 50, kernel_size=(1, 3), padding=(0, 1)),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(50),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            # Layer 2: 50 → 25 channels
            nn.Conv2d(50, 25, kernel_size=(1, 3), padding=(0, 1)),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(25),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
        )

        # Tính flatten size
        self.flatten_size = self._get_flatten_size()

    def _get_flatten_size(self) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, self.input_dim)
            out = self._forward_conv(dummy)
            return int(out.numel())

    def _forward_conv(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape và forward qua conv layers."""
        # (B, 63) → (B, 1, 1, 63) để dùng với Conv2d
        B = x.size(0)
        x = x.view(B, 1, 1, self.input_dim)
        return self.conv_layers(x)

    def forward(self, landmarks: torch.Tensor) -> torch.Tensor:
        """
        Args:
            landmarks: Tensor shape (B, 63) — normalized landmark coords.
                       Zeros nếu MediaPipe không detect được tay.

        Returns:
            Tensor shape (B, flatten_size)
        """
        x = self._forward_conv(landmarks)
        return x.flatten(start_dim=1)


# =============================================================================
# Complete Model — Dual-Input CNN
# =============================================================================


class CompleteModel(nn.Module):
    """
    Dual-input CNN: Grayscale Branch + Landmark Branch → Concatenate → FC head.

    Args:
        num_classes (int): Số lớp phân loại. Default 24.
        input_channels (int): Số channels grayscale input. Default 1.
        input_size (tuple): Kích thước spatial grayscale (H, W). Default (50, 50).
        dropout_prob (float): Dropout probability. Default 0.2.
        num_landmarks (int): Số landmark points. Default 21.
        coords_per_landmark (int): Số tọa độ mỗi landmark (x, y, z). Default 3.
    """

    def __init__(
        self,
        num_classes: int = 24,
        input_channels: int = 1,
        input_size: tuple = (50, 50),
        dropout_prob: float = 0.2,
        num_landmarks: int = 21,
        coords_per_landmark: int = 3,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob
        self.landmark_dim = num_landmarks * coords_per_landmark  # 63

        # ── Grayscale Branch: BaselineCNN encoder (không có head) ──────────
        self.grayscale_branch = BaselineCNN(
            num_classes=num_classes,
            input_channels=input_channels,
            input_size=input_size,
            dropout_prob=dropout_prob,
            include_classifier=False,  # Chỉ dùng làm feature extractor
        )

        # ── Landmark Branch: Shallow CNN ───────────────────────────────────
        self.landmark_branch = LandmarkBranch(input_dim=self.landmark_dim)

        # ── Fusion: Concatenate → Classification Head ──────────────────────
        fused_size = (
            self.grayscale_branch.flatten_size + self.landmark_branch.flatten_size
        )

        self.classifier = nn.Sequential(
            nn.Linear(fused_size, 384),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_prob),
            nn.Linear(384, num_classes),
        )

    def forward(
        self,
        grayscale: torch.Tensor,
        landmarks: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass dual-input.

        Args:
            grayscale: Tensor shape (B, 1, 50, 50) — preprocessed grayscale image.
            landmarks: Tensor shape (B, 63) — MediaPipe landmark coords,
                       normalized và fill zeros nếu không detect được.
            **kwargs: Bỏ qua color arrays và các args thừa.

        Returns:
            logits: Tensor shape (B, num_classes)
        """
        # Branch 1: Grayscale → flatten features
        gray_feat = self.grayscale_branch.forward_features(grayscale)

        # Branch 2: Landmarks → flatten features
        lm_feat = self.landmark_branch(landmarks)

        # Fusion: Concatenate theo dim=1
        fused = torch.cat([gray_feat, lm_feat], dim=1)

        return self.classifier(fused)

    def __repr__(self) -> str:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        gray_flat = self.grayscale_branch.flatten_size
        lm_flat = self.landmark_branch.flatten_size
        return (
            f"CompleteModel(\n"
            f"  grayscale_branch : BaselineCNN encoder  → flatten {gray_flat}\n"
            f"  landmark_branch  : ShallowCNN           → flatten {lm_flat}\n"
            f"  fused_size       : {gray_flat + lm_flat}\n"
            f"  classifier       : FC(384) → Dropout → FC({self.num_classes})\n"
            f"  dropout          : {self.dropout_prob}\n"
            f"  total_params     : {total:,}\n"
            f"  trainable_params : {trainable:,}\n"
            f")"
        )
