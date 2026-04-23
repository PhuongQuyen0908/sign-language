"""
File: src/data/transforms.py

Pipeline tiền xử lý và tăng cường dữ liệu

Tương ứng với Section 3.2 và Section 4 trong paper
- Preprocessing: grayscale -> sharpen -> resize 50x50 -> normalize
- Augmentation: salt & pepper noise, random rotation, random zoom, random shift, random horizontal flip, random crop

Hai class chính:
- Gray
"""

import random
from typing import Optional, Tuple
import torch
import numpy as np
from PIL import Image, ImageFilter
from torchvision import transforms
from torchvision.transforms import functional as F


SHARPEN_KERNEL = ImageFilter.Kernel(
    size=(3, 3), kernel=[-1, -1, -1, -1, 9, -1, -1, -1, -1], scale=1, offset=0
)


class SaltAndPepperNoise:
    """
    Thêm salt-and-pepper noise vào ảnh PIL

    Args:
        prob (float): xác suất mỗi pixe bị noise. Paper dùng 0.05
    """

    def __init__(self, prob: float = 0.05):
        assert 0.0 <= prob <= 1.0, "prob phải trong [0,1]"
        self.prob = prob

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img, dtype=np.float32)
        h, w = arr.shape[:2]

        # Tạo ra một tấm lưới cùng kích thước ảnh, chứa các số ngẫu nhiên từ 0.0 đến 1.0
        noise_mask = np.random.random((h, w))

        # Salt (trắng = 255)
        salt_mask = noise_mask < (self.prob / 2)

        # Pepper (đen = 0)
        pepper_mask = (noise_mask >= (self.prob / 2)) & (noise_mask < self.prob)

        if arr.ndim == 2:
            # Grayscale
            arr[salt_mask] = 255.0
            arr[pepper_mask] = 0.0
        else:
            # RGB
            arr[salt_mask] = [255.0, 255.0, 255.0]
            arr[pepper_mask] = [0.0, 0.0, 0.0]

        return Image.fromarray(arr.astype(np.uint8))

    def __repr__(self) -> str:
        return f"SaltAndPepperNoise(prob={self.prob})"


class RandomZoom:
    """
    Zoom ngẫu nhiên vào trung tâm ảnh, sauu đó resize về kích thước gốc.
    Mục tiêu là giúp mô hình học được cách nhận diện đối tượng ở các kích cỡ khác nhau mà không làm thay đổi kích thước đầu vào của mạng.
    Ý nghĩa: thay vì dùng nguyên bức ảnh gốc, class này sẽ cắt một phần vùng trung tâm => zoom to =>
    đối tượng trong ảnh sẽ to hơn và các chi tiết ở rìa ảnh sẽ biến mất

    Args:
        factor (float): Mức zoom tối đa. Ví dụ factor = 0.10 nghĩa là có thể zoom vào sâu tối đa 10% của ảnh
        Paper dùng 0.10 (10%)
    """

    def __init__(self, factor: float = 0.10):
        assert factor >= 0.0, "factor phải >= 0.0"
        self.factor = factor

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        zoom = random.uniform(0.0, self.factor)

        # Crop box: thu nhỏ từ tâm
        # Phần bị cắt bỏ ở 4 phía bằng nhau
        left = int(w * zoom / 2)
        top = int(h * zoom / 2)
        right = int(w * (1 - zoom / 2))
        bottom = int(h * (1 - zoom / 2))

        cropped = img.crop((left, top, right, bottom))
        return cropped.resize((w, h), resample=Image.BICUBIC)

    def __repr__(self) -> str:
        return f"RandomZoom(factor={self.factor})"


class RandomShift:
    """
    Dịch chuyển ảnh ngẫu nhiên theo chiều ngang và chiều dọc
    Vùng trống đưuọc fill bằng màu đen (0)

    Args:
        fraction (float): Shift tối đa được tính theo tỉ lệ kích thước ảnh.
        Paper dùng 0.1 (10%)
    """

    def __init__(self, fraction: float = 0.10):
        self.fraction = fraction

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        max_dx = int(w * self.fraction)
        max_dy = int(h * self.fraction)
        dx = random.randint(-max_dx, max_dx)
        dy = random.randint(-max_dy, max_dy)

        # Dùng afine transform để shift
        shifted = F.affine(
            img,
            angle=0,  # không xoay
            translate=(dx, dy),
            scale=1.0,  # không zoom
            shear=0,  # không shear
            fill=0,  # fill vùng trống bằng màu đen
        )
        return shifted

    def __repr__(self) -> str:
        return f"RandomShift(fraction={self.fraction})"


# =====================================================
# Augmentation Pipeline - kết hợp tất cả augmentation technique từ paper
# Chỉ áp dụng cho train set
# =====================================================


class AugmentationPipeline:
    """
    Áp dụng toàn bộ augmentation pipeline như mô tả trong Section 3.2 và 4
    1. Salt & Peppper Noise (prob = 0.05)
    2. Random Rotation (±10 độ)
    3. Random Zoom (10%)
    4. Random shift (fraction = 0.1)
    5. Random horizontal flip (p = 0.5)
    6. Random Crop (50x50)

    Mô tả cách hoạt động
    - Khi gọi: aug = AugmentationPipeline, img_out = aug(img)
    - Thì class này sẽ hoạt động theo thứ tự từ 1 -> 6

    """

    def __init__(
        self, cfg: Optional[dict] = None, target_size: Tuple[int, int] = (50, 50)
    ):
        self.target_size = target_size
        # Giá trị mặc định theo paper
        _defaults = {
            "salt_and_pepper": {"enabled": True, "prob": 0.05},
            "random_rotation": {"enabled": True, "degrees": 10},
            "random_zoom": {"enabled": True, "factor": 0.10},
            "random_shift": {"enabled": True, "fraction": 0.10},
            "random_horizontal_flip": {"enabled": True, "prob": 0.50},
            "random_crop": {"enabled": True, "size": list(target_size)},
        }
        cfg = cfg or {}

        def _get(key, sub_key, default):
            return cfg.get(key, {}).get(sub_key, _defaults[key][sub_key])

        # Build transform list theo thứ tự paper áp dụng
        aug_list = []

        # 1. Salt & Pepper Noise
        if _get("salt_and_pepper", "enabled", True):
            aug_list.append(
                SaltAndPepperNoise(prob=_get("salt_and_pepper", "prob", 0.05))
            )

        # 2. Random Rotation
        if _get("random_rotation", "enabled", True):
            degrees = _get("random_rotation", "degrees", 10)
            aug_list.append(transforms.RandomRotation(degrees=degrees, fill=0))

        # 3. Random Zoom
        if _get("random_zoom", "enabled", True):
            aug_list.append(RandomZoom(factor=_get("random_zoom", "factor", 0.10)))

        # 4. Random Shift
        if _get("random_shift", "enabled", True):
            aug_list.append(
                RandomShift(fraction=_get("random_shift", "fraction", 0.10))
            )

        # 5. Random Horizontal Flip
        if _get("random_horizontal_flip", "enabled", True):
            aug_list.append(
                transforms.RandomHorizontalFlip(
                    p=_get("random_horizontal_flip", "prob", 0.50)
                )
            )

        # 6. Random Crop
        if _get("random_crop", "enabled", True):
            crop_size = _get("random_crop", "size", list(target_size))
            aug_list.append(
                transforms.RandomCrop(
                    size=crop_size, padding=4, pad_if_needed=True, fill=0
                )
            )

        self.pipeline = transforms.Compose(aug_list)

    def __call__(self, img: Image.Image) -> Image.Image:
        return self.pipeline(img)

    def __repr__(self) -> str:
        return f"AugmentationPipeline(pipeline = {self.pipeline})"


# ============================================
# GRAYSCALE Preprocessor - Channel 1 của model
# Theo paper: grayscale → sharpen → resize 50×50 → normalize
# ============================================


class GrayscalePreprocessor:
    """
    Tiền xử lý ảnh cho input channel 1 (grayscale)

    Pipeline:
    [Augmentation (nếu đó là tập train)] -> Grayscale -> Sharpen -> Resize 50x50 -> ToTenSor -> Normalize(mean = 0.5, std = 0.5)

     Args:
        target_size (tuple): Kích thước output. Default (50, 50).
        sharpen (bool): Có áp dụng sharpening filter không. Default True.
        mean (float): Mean để normalize. Default 0.5.
        std (float): Std để normalize. Default 0.5.
        augmentation (AugmentationPipeline | None): Pipeline augmentation, chỉ truyền vào khi is_train=True.
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (50, 50),
        sharpen: bool = True,
        mean: float = 0.5,
        std: float = 0.5,
        augmentation: Optional[AugmentationPipeline] = None,
    ):
        self.target_size = target_size
        self.sharpen = sharpen
        self.mean = mean
        self.std = std
        self.augmentation = augmentation
        self.to_tensor_normalize = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[self.mean], std=[self.std]),
            ]
        )

    def __call__(self, img: Image.Image) -> torch.Tensor:
        # Chỉ áp dụng augmentation khi train
        if self.augmentation is not None:
            img = self.augmentation(img)

        # Chuyển sang Grayscale
        img = img.convert("L")  # Grayscale

        # Sharpen
        if self.sharpen:
            img = img.filter(SHARPEN_KERNEL)

        # Resize
        img = img.resize(size=self.target_size, resample=Image.BILINEAR)

        return self.to_tensor_normalize(img)

    def __repr__(self) -> str:
        return (
            f"GrayscalePreprocessor("
            f"target_size={self.target_size}, "
            f"sharpen={self.sharpen}, "
            f"augmentation={self.augmentation is not None})"
        )


# ============================================
# COLOR PREPROCESSOR
# ============================================


class ColorPreprocessor:
    """
    Tiền xử lý ảnh cho input channel 2 (RGB). Đầu vào của Mediapipe

    Pipeline: RGB -> Resize 224x224 -> (Normalize KHÔNG áp dụng — MediaPipe expects raw uint8 RGB)

    Args:
        target_size (tuple): Kích thước output. Default (224, 224).
    """

    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        self.target_size = target_size

    def __call__(self, img: Image.Image) -> np.ndarray:
        img = img.convert("RGB")
        img = img.resize(size=self.target_size, resample=Image.BILINEAR)
        return np.array(img)

    def __repr__(self) -> str:
        return f"ColorPreprocessor(target_size={self.target_size})"


# =====================================================
# Factory function - get_transforms()
# =====================================================


def get_transforms(
    split: str,
    cfg_preprocessing: Optional[dict] = None,
    cfg_augmentation: Optional[dict] = None,
    use_landmarks: bool = False,
) -> dict:
    """
    Factory function trả về dict chứa các transform phù hợp với split.

    Args:
        split (str): "train" | "val" | "test"
        cfg_preprocessing (dict | None): Sub-dict từ data.yaml → preprocessing
        cfg_augmentation (dict | None): Sub-dict từ data.yaml → augmentation
        use_landmarks (bool): Có cần ColorPreprocessor cho MediaPipe không.

    Returns:
        dict với các keys:
            "grayscale" : GrayscalePreprocessor
            "color"     : ColorPreprocessor (chỉ khi use_landmarks=True)

    Example:
        >>> tfms = get_transforms("train", cfg_preprocessing, cfg_augmentation, use_landmarks=True)
        >>> gray_tensor = tfms["grayscale"](pil_image)
        >>> color_arr   = tfms["color"](pil_image)
    """
    cfg_preprocessing = cfg_preprocessing or {}
    cfg_augmentation = cfg_augmentation or {}

    is_train = split == "train"

    # Đọc config preprocessing
    gray_cfg = cfg_preprocessing.get("grayscale", {})
    target_size = tuple(gray_cfg.get("target_size", [50, 50]))
    sharpen = gray_cfg.get("sharpen", True)
    mean = (
        gray_cfg.get("mean", [0.5])[0]
        if isinstance(gray_cfg.get("mean", 0.5), list)
        else gray_cfg.get("mean", 0.5)
    )
    std = (
        gray_cfg.get("std", [0.5])[0]
        if isinstance(gray_cfg.get("std", 0.5), list)
        else gray_cfg.get("std", 0.5)
    )

    color_cfg = cfg_preprocessing.get("color", {})
    color_size = tuple(color_cfg.get("target_size", [224, 224]))

    # Augmentation chỉ cho training
    augmentation = None
    if is_train and cfg_augmentation.get("enabled", False):
        augmentation = AugmentationPipeline(
            cfg=cfg_augmentation,
            target_size=target_size,
        )

    result = {
        "grayscale": GrayscalePreprocessor(
            target_size=target_size,
            sharpen=sharpen,
            mean=mean,
            std=std,
            augmentation=augmentation,
        )
    }

    if use_landmarks:
        result["color"] = ColorPreprocessor(target_size=color_size)

    return result
