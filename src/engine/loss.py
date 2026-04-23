"""
loss.py
=======
Loss function cho ASL Sign Language Recognition.

Paper sử dụng Cross-Entropy Loss (Equation 1):
    L_CE(y, ŷ) = -Σ y_i * log(ŷ_i)

Sử dụng:
    >>> from src.engine.loss import build_loss
    >>> criterion = build_loss({"name": "cross_entropy"})
"""

import torch.nn as nn


def build_loss(cfg_loss: dict = None) -> nn.Module:
    """
    Factory tạo loss function từ config.

    Args:
        cfg_loss (dict): Sub-dict từ config.yaml → loss.
                         Ví dụ: {"name": "cross_entropy"}

    Returns:
        nn.Module: Loss function.

    Raises:
        ValueError: Nếu loss name không được hỗ trợ.
    """
    cfg_loss = cfg_loss or {}
    name = cfg_loss.get("name", "cross_entropy").lower()

    if name == "cross_entropy":
        return nn.CrossEntropyLoss()
    else:
        raise ValueError(
            f"Loss '{name}' không được hỗ trợ. Các lựa chọn: ['cross_entropy']"
        )
