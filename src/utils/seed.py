"""
File: scr / utils / seed.py
=======
Đảm bảo reproducibility cho toàn bộ pipeline.

Seed các thành phần:
  - random (Python stdlib)
  - numpy
  - torch (CPU + CUDA)
  - torch.backends.cudnn (deterministic mode)

Sử dụng:
  >>> from src.utils.seed import set_seed
  >>> set_seed(42)
"""

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    Đặt seed cho tất cả random generators để kết quả có thể lặp lại.

    Args:
        seed (int): Giá trị seed. Default 42.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Deterministic mode — chậm hơn nhưng đảm bảo reproducible
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Đảm bảo các operation trên CPU cũng deterministic
    os.environ["PYTHONHASHSEED"] = str(seed)
