"""
simple_cnn.py
=============
Simple CNN — proof-of-concept model (Section 3.1 trong paper).

Kiến trúc:
    Input (1, 50, 50)
    → Conv(32) + ReLU + MaxPool(2×2)
    → Conv(64) + ReLU + MaxPool(2×2)
    → Flatten
    → FC(128) + ReLU
    → FC(num_classes)

Kết quả paper:
    - Small dataset: 98.14% validation accuracy
    - Large dataset: 57.45% validation accuracy
"""

import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """
    Mô tả kiến trúc:
        Mô hình Simple CNN xử lý ảnh xám (grasyscale) và đã được resize về kích thước 50x50
        Mô hình gồm 2 lớp tích chập:
        >>>>> Block 1:
        - Số kênh đầu ra: 32
        - Hàm kích hoạt: ReLu
        - Lớp Pooling: Max Pooling với kích thước 2x2
        >>>>> Block 2:
        - Số kênh đầu ra: 64
        - Hàm kích hoạt: ReLu
        - Lớp Pooling: Max Pooling với kích thước 2x2

    Args:
        num_classes (int): Số lớp phân loại. Default là 24
        input_channels (int) Số channels input. Default là 1 (grayscale)
        input_size (tuple): Kích thước spatial input
    """

    def __init__(
        self,
        num_classes: int = 24,
        input_channels: int = 1,
        input_size: tuple = (50, 50),
    ):
        super().__init__()
        self.num_classes = num_classes
        self.input_channels = input_channels
        self.input_size = input_size

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(
                in_channels=input_channels, out_channels=32, kernel_size=3, padding=1
            ),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Làm phẳng vector
        flatten_size = self._get_flatten_size()

        # Lớp Fully connected layer
        self.classifier = nn.Sequential(
            nn.Linear(flatten_size, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, grayscale: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Định nghĩa luồng dữ liệu qua mô hình:

        Args:
            grayscale (torch.Tensor): Tensor đầu vào có shape (batch_size, 1, 50, 50) - grayscale image batch
            **kwargs:

        Returns:
            torch.Tensor: Tensor đầu ra có shape (batch_size, num_classes)
        """
        x = self.features(grayscale)
        x = x.flatten(start_dim=1)
        x = self.classifier(x)
        return x

    def _get_flatten_size(self) -> int:
        """Tính toán kích thước của vector sau khi flatten để định nghĩa lớp fully connected."""
        with torch.no_grad():
            dummy_input = torch.zeros(1, self.input_channels, *self.input_size)
            out = self.features(dummy_input)
        return int(out.numel())

    def __repr__(self) -> str:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return (
            f"SimpleCNN(\n"
            f"  input=({self.input_channels}, {self.input_size[0]}, {self.input_size[1]})\n"
            f"  num_classes={self.num_classes}\n"
            f"  total_params={total:,}\n"
            f"  trainable_params={trainable:,}\n"
            f")"
        )
