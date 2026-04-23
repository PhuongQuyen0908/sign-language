"""
File: src/data/dataloader.py


Factory tạo DataLoader cho ASL Sign Language Recognition.

Xử lý đặc biệt cho dual-input mode (grayscale + landmarks):
  - collate_fn tùy chỉnh để batch dict samples đúng cách
  - color arrays (numpy) được giữ nguyên dạng list (MediaPipe xử lý từng ảnh)

Sử dụng:
  >>> from src.data.dataloader import build_dataloaders
  >>> loaders = build_dataloaders(datasets, cfg_training)
  >>> for batch in loaders["train"]:
  ...     gray   = batch["grayscale"]   # Tensor (B, 1, 50, 50)
  ...     labels = batch["label"]       # Tensor (B,)
  ...     colors = batch.get("color")   # List[ndarray] độ dài B (nếu dual-input)
"""

from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import ASLDataset


# =============================================================================
# Custom Collate Function — xử lý batch dict chứa cả Tensor lẫn numpy array
# =============================================================================


def asl_collate_fn(batch: List[dict]) -> dict:
    """
    Collate function tùy chỉnh cho ASLDataset.

    Xử lý 2 loại giá trị trong mỗi sample:
      - Tensor  (grayscale): stack thành batch Tensor (B, C, H, W)
      - int     (label):     chuyển thành LongTensor  (B,)
      - ndarray (color):     giữ nguyên dạng List[ndarray] — MediaPipe
                             xử lý từng ảnh, không stack thành Tensor

    Args:
        batch: List[dict] — danh sách sample từ Dataset.__getitem__

    Returns:
        dict với:
            "grayscale" : Tensor shape (B, 1, 50, 50)
            "label"     : LongTensor shape (B,)
            "color"     : List[np.ndarray] shape mỗi phần tử (224, 224, 3)
                          (chỉ có nếu use_landmarks=True)
    """
    collated: dict = {}

    for key in batch[0].keys():
        values = [sample[key] for sample in batch]

        if isinstance(values[0], torch.Tensor):
            # Grayscale tensors → stack
            collated[key] = torch.stack(values, dim=0)

        elif isinstance(values[0], int):
            # Labels → LongTensor
            collated[key] = torch.tensor(values, dtype=torch.long)

        elif isinstance(values[0], np.ndarray):
            # Color arrays cho MediaPipe → giữ nguyên dạng list
            # (MediaPipe không hỗ trợ batch processing)
            collated[key] = values

        else:
            # Fallback: giữ nguyên
            collated[key] = values

    return collated


# =============================================================================
# build_dataloaders() — Factory chính
# =============================================================================


def build_dataloaders(
    datasets: Dict[str, ASLDataset],
    cfg_training: Optional[dict] = None,
) -> Dict[str, DataLoader]:
    """
    Tạo DataLoader cho train/val/test từ dict datasets.

    Args:
        datasets (Dict[str, ASLDataset]): Output của build_datasets().
        cfg_training (dict | None): Sub-dict từ config.yaml → training
                                     hoặc model config → training.

    Returns:
        Dict {"train": DataLoader, "val": DataLoader, "test": DataLoader}

    Example:
        >>> import yaml
        >>> cfg_data    = yaml.safe_load(open("configs/data.yaml"))
        >>> cfg_training= yaml.safe_load(open("configs/config.yaml"))["training"]
        >>> datasets    = build_datasets(cfg_data)
        >>> loaders     = build_dataloaders(datasets, cfg_training)
        >>> batch = next(iter(loaders["train"]))
        >>> print(batch["grayscale"].shape)  # torch.Size([64, 1, 50, 50])
        >>> print(batch["label"].shape)      # torch.Size([64])
    """
    cfg_training = cfg_training or {}

    batch_size = cfg_training.get("batch_size", 64)
    num_workers = cfg_training.get("num_workers", 0)
    pin_memory = cfg_training.get("pin_memory", True)

    loaders: Dict[str, DataLoader] = {}

    for split_name, dataset in datasets.items():
        is_train = split_name == "train"

        loaders[split_name] = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=is_train,  # Shuffle chỉ training
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=is_train,  # Drop last batch không đủ size khi training
            collate_fn=asl_collate_fn,
            persistent_workers=(num_workers > 0),  # Giữ worker processes giữa các epoch
        )

    _print_loader_summary(loaders, batch_size)
    return loaders


# =============================================================================
# Helper — In thống kê DataLoader
# =============================================================================


def _print_loader_summary(loaders: Dict[str, DataLoader], batch_size: int) -> None:
    print(f"\n{'─' * 45}")
    print(f"  DataLoaders  (batch_size={batch_size})")
    print(f"{'─' * 45}")
    for split_name, loader in loaders.items():
        n_batches = len(loader)
        n_samples = len(loader.dataset)
        print(f"  {split_name:<6}: {n_samples:>7,} ảnh  →  {n_batches:>5,} batches")
    print(f"{'─' * 45}\n")
