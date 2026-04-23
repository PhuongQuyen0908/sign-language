"""
dataset.py
==========
PyTorch Dataset cho ASL Sign Language Recognition.

Hỗ trợ:
  - Dataset nhỏ (Pugeault & Bowden, 65k ảnh)
  - Dataset lớn (Sau 2022, 233k ảnh)
  - Single-input mode (chỉ grayscale)
  - Dual-input mode  (grayscale + MediaPipe landmarks)

Cấu trúc thư mục dataset được hỗ trợ:
  data/raw/<dataset_name>/
      <CLASS_A>/
          img001.jpg
          img002.jpg
          ...
      <CLASS_B>/
          ...

Sử dụng:
  >>> from src.data.dataset import ASLDataset, build_datasets
  >>> datasets = build_datasets(cfg_data, cfg_model)
  >>> train_ds = datasets["train"]
  >>> sample = train_ds[0]  # {"grayscale": Tensor, "label": int}
  >>>                       # hoặc {"grayscale": Tensor, "color": ndarray, "label": int}
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset

from src.data.transforms import get_transforms


ASL_CLASSES = [
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
]

# Classes bị loại khỏi dataset lớn (ngoài J và Z)
EXCLUDED_LARGE = {"J", "Z", "del", "nothing", "space"}


def _scan_image_dir(
    root_dir: Path,
    classes: List[str],
    valid_extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp"),
) -> Tuple[List[Path], List[int]]:
    """
    Quét qua thư mục root_dir, trả về danh sách (đường dẫn ảnh, label index)

    Args:
      root_dir: Thư mục gốc chứa các subfolder tên class
      classes: Danh sách tên class theo thứ tự (index = label)
      valid_extensions: Các extension còn lại

    Returns:
      (file_paths, labels): Hai list có cùng độ dài
    """

    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    file_paths = []
    labels = []

    root_dir = Path(root_dir)
    if not root_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {root_dir}")

    for class_name in sorted(root_dir.iterdir()):
        if not class_name.is_dir():
            continue
        folder_name = class_name.name.upper()
        if folder_name not in class_to_idx:
            continue  # Bỏ qua class không nằm trong danh sách (J,Z,delete)

        idx = class_to_idx[folder_name]
        for img_file in sorted(class_name.iterdir()):
            if img_file.is_file() and img_file.suffix.lower() in valid_extensions:
                file_paths.append(img_file)
                labels.append(idx)

    if len(file_paths) == 0:
        raise RuntimeError(
            f"Không tìm thấy ảnh nào trong {root_dir}",
            "Kiểm ra cấu trúc thư mục hoặc đường dẫn hiện tại",
        )

    return file_paths, labels


def _split_dataset(
    file_paths: List[Path],
    labels: List[int],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    random_state: int = 42,
    stratified: bool = True,
) -> Dict[str, Tuple[List[Path], List[int]]]:
    """
    Chia dataset theo tỉ lệ 70/15/15 (train/val/test) theo paper
    Args:
      stratified: Giữu tỷ lệ class đều nhau ở mỗi split

    Returns:
      Dict{
        "train": (file_paths_train, labels_train),
        "val": (file_paths_val, labels_val),
        "test": (file_paths_test, labels_test)
      }
    """
    stratify = labels if stratified else None
    # Bước 1: Tách test ra trước
    test_ratio = 1.0 - train_ratio - val_ratio
    paths_trainval, paths_test, labels_trainval, labels_test = train_test_split(
        file_paths,
        labels,
        test_size=test_ratio,
        random_state=random_state,
        stratify=stratify,
    )

    # Bước 2: Tách val từ phần còn lại
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    stratify_trainval = labels_trainval if stratified else None
    paths_train, paths_val, labels_train, labels_val = train_test_split(
        paths_trainval,
        labels_trainval,
        test_size=val_ratio_adjusted,
        random_state=random_state,
        stratify=stratify_trainval,
    )

    return {
        "train": (paths_train, labels_train),
        "val": (paths_val, labels_val),
        "test": (paths_test, labels_test),
    }


# ============================
# ASLDataset - PyTorch Dataset chính
# ============================


class ASLDataset(Dataset):
    """
    PyTorch Dataset cho ASL fingerspelling recognition.

    Hỗ trợ 2 chế độ:
      - single_input: Trả về {"grayscale": Tensor(1,50,50), "label": int}
      - dual_input:   Trả về {"grayscale": Tensor(1,50,50),
                               "color": ndarray(224,224,3),
                               "label": int}

    Args:
        file_paths (List[Path]): Danh sách đường dẫn ảnh.
        labels (List[int]): Nhãn tương ứng.
        split (str): "train" | "val" | "test" — quyết định có augment không.
        classes (List[str]): Danh sách tên class.
        cfg_preprocessing (dict): Sub-dict từ data.yaml → preprocessing.
        cfg_augmentation (dict): Sub-dict từ data.yaml → augmentation.
        use_landmarks (bool): True → bật dual-input mode.
    """

    def __init__(
        self,
        file_paths: List[Path],
        labels: List[int],
        split: str,
        classes: List[str],
        cfg_preprocessing: Dict,
        cfg_augmentation: Dict,
        use_landmarks: bool = False,
    ):
        self.file_paths = file_paths
        self.labels = labels
        self.split = split
        self.classes = classes
        self.cfg_preprocessing = cfg_preprocessing
        self.cfg_augmentation = cfg_augmentation
        self.use_landmarks = use_landmarks

        # Build transforms
        self.transforms = get_transforms(
            split=split,
            cfg_preprocessing=cfg_preprocessing,
            cfg_augmentation=cfg_augmentation,
            use_landmarks=use_landmarks,
        )

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Dict:
        img_path = self.file_paths[idx]
        label = self.labels[idx]

        # Load ảnh gốc (color)
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Không thể mở ảnh: {img_path}") from e

        sample = {"label": label}
        sample["grayscale"] = self.transforms["grayscale"](img)
        if self.use_landmarks:
            sample["color"] = self.transforms["color"](img)

        return sample

    def get_class_name(self, idx: int) -> str:
        """Trả về tên class cho index label"""
        label_idx = self.labels[idx]
        return self.classes[label_idx]

    def class_distribution(self) -> Dict[str, int]:
        """
        Đếm số ảnh mỗi clas trong split
        """
        dist: Dict[str, int] = {cls: 0 for cls in self.classes}
        for lbl in self.labels:
            cls_name = self.classes[lbl]
            dist[cls_name] += 1
        return dist

    def __repr__(self) -> str:
        return (
            f"ASLDataset(split={self.split}, num_samples={len(self)}, num_classes = {len(self.classes)},"
            f"use_landmarks={self.use_landmarks})"
        )


def build_datasets(
    cfg_data: dict,
    cfg_model: Optional[dict] = None,
) -> Dict[str, ASLDataset]:
    """
    Tạo train/val/test ASLDataset từ cấu hình YAML.

    Args:
        cfg_data (dict): Nội dung đầy đủ của data.yaml.
        cfg_model (dict | None): Config model (baseline.yaml hoặc complete.yaml)
                                  để lấy augmentation_enabled, landmarks_enabled.

    Returns:
        Dict {"train": ASLDataset, "val": ASLDataset, "test": ASLDataset}

    Example:
        >>> import yaml
        >>> cfg_data  = yaml.safe_load(open("configs/data.yaml"))
        >>> cfg_model = yaml.safe_load(open("configs/model/baseline.yaml"))["baseline_aug"]
        >>> datasets  = build_datasets(cfg_data, cfg_model)
        >>> print(datasets["train"])
    """
    cfg_model = cfg_model or {}

    # Xác định dataset đang dùng ("small" | "large")
    active = cfg_data.get("active_dataset", "small")
    ds_cfg = cfg_data[active]

    raw_dir = Path(ds_cfg["raw_dir"])
    classes = ds_cfg["classes"]

    # Lấy settings từ model config (ưu tiên) hoặc data config
    data_section = cfg_model.get("data", {})
    use_landmarks = data_section.get("landmarks_enabled", False)
    augmentation_on = data_section.get("augmentation_enabled", False)

    # Merge augmentation config
    cfg_augmentation = cfg_data.get("augmentation", {}).copy()
    cfg_augmentation["enabled"] = augmentation_on

    # Override augmentation params nếu model config có định nghĩa riêng
    model_aug = data_section.get("augmentation", {})
    if model_aug:
        for key, val in model_aug.items():
            if key in cfg_augmentation and isinstance(val, dict):
                cfg_augmentation[key].update(val)
            else:
                cfg_augmentation[key] = val

    cfg_preprocessing = cfg_data.get("preprocessing", {})
    cfg_split = cfg_data.get("split", {})

    # Scan toàn bộ ảnh từ thư mục raw
    file_paths, labels = _scan_image_dir(raw_dir, classes)

    # Chia train/val/test
    splits = _split_dataset(
        file_paths=file_paths,
        labels=labels,
        train_ratio=cfg_split.get("train", 0.70),
        val_ratio=cfg_split.get("val", 0.15),
        random_state=cfg_split.get("random_state", 42),
        stratified=cfg_split.get("stratified", True),
    )

    datasets: Dict[str, ASLDataset] = {}
    for split_name, (paths, lbls) in splits.items():
        datasets[split_name] = ASLDataset(
            file_paths=paths,
            labels=lbls,
            split=split_name,
            classes=classes,
            cfg_preprocessing=cfg_preprocessing,
            # Augmentation chỉ cho training
            cfg_augmentation=cfg_augmentation
            if split_name == "train"
            else {"enabled": False},
            use_landmarks=use_landmarks,
        )

    _print_dataset_summary(datasets, active)
    return datasets


# =============================================================================
# Helper — In thống kê dataset
# =============================================================================


def _print_dataset_summary(datasets: Dict[str, ASLDataset], dataset_name: str) -> None:
    total = sum(len(ds) for ds in datasets.values())
    print(f"\n{'=' * 55}")
    print(f"  Dataset: {dataset_name.upper()}")
    print(f"{'=' * 55}")
    for split_name, ds in datasets.items():
        pct = len(ds) / total * 100
        aug = (
            " - aug"
            if (
                split_name == "train"
                and ds.transforms["grayscale"].augmentation is not None
            )
            else ""
        )
        lm = " - landmarks" if ds.use_landmarks else ""
        flags = "  ".join(filter(None, [aug, lm]))
        print(f"  {split_name:<6}: {len(ds):>7,} ảnh  ({pct:4.1f}%)  {flags}")
    print(f"  {'─' * 45}")
    print(f"  Total  : {total:>7,} ảnh")
    print(f"  Classes: {len(datasets['train'].classes)}")
    print(f"{'=' * 55}\n")
