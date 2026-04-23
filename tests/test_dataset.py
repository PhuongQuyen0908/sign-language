"""
tests/test_dataset.py
=====================
Unit tests cho Data Layer: transforms, dataset, dataloader.

Chạy:
    pytest tests/test_dataset.py -v
    pytest tests/test_dataset.py -v --cov=src/data
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

# ---------------------------------------------------------------------------
# Fixtures — tạo dữ liệu giả để test không cần dataset thật
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_rgb_image() -> Image.Image:
    """Ảnh RGB ngẫu nhiên 100×100."""
    arr = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


@pytest.fixture
def fake_dataset_dir(tmp_path: Path) -> Path:
    """
    Tạo cấu trúc thư mục dataset giả:
        tmp_path/
            A/  img_0.jpg ... img_9.jpg
            B/  img_0.jpg ... img_9.jpg
            C/  img_0.jpg ... img_9.jpg
    """
    classes = ["A", "B", "C"]
    for cls in classes:
        cls_dir = tmp_path / cls
        cls_dir.mkdir()
        for i in range(10):
            arr = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(cls_dir / f"img_{i}.jpg")
    return tmp_path


@pytest.fixture
def cfg_data_small(fake_dataset_dir: Path) -> dict:
    """Config data.yaml tối giản trỏ vào fake dataset."""
    return {
        "active_dataset": "small",
        "small": {
            "name": "test_small",
            "num_classes": 3,
            "raw_dir": str(fake_dataset_dir),
            "classes": ["A", "B", "C"],
        },
        "split": {"train": 0.70, "val": 0.15, "random_state": 42, "stratified": True},
        "preprocessing": {
            "grayscale": {
                "target_size": [50, 50],
                "sharpen": True,
                "mean": [0.5],
                "std": [0.5],
            },
            "color": {"target_size": [224, 224]},
        },
        "augmentation": {
            "enabled": False,
            "salt_and_pepper": {"enabled": True, "prob": 0.05},
            "random_rotation": {"enabled": True, "degrees": 10},
            "random_zoom": {"enabled": True, "factor": 0.10},
            "random_shift": {"enabled": True, "fraction": 0.10},
            "random_horizontal_flip": {"enabled": True, "prob": 0.50},
            "random_crop": {"enabled": True, "size": [50, 50]},
        },
    }


# ===========================================================================
# Tests: Transforms
# ===========================================================================


class TestSaltAndPepperNoise:
    def test_output_shape_unchanged(self, sample_rgb_image):
        from src.data.transforms import SaltAndPepperNoise

        tfm = SaltAndPepperNoise(prob=0.05)
        out = tfm(sample_rgb_image)
        assert out.size == sample_rgb_image.size

    def test_grayscale_input(self):
        from src.data.transforms import SaltAndPepperNoise

        gray = Image.fromarray(
            np.random.randint(0, 256, (50, 50), dtype=np.uint8), mode="L"
        )
        tfm = SaltAndPepperNoise(prob=0.1)
        out = tfm(gray)
        assert out.size == gray.size

    def test_prob_zero_no_change(self, sample_rgb_image):
        from src.data.transforms import SaltAndPepperNoise

        tfm = SaltAndPepperNoise(prob=0.0)
        out = tfm(sample_rgb_image)
        np.testing.assert_array_equal(np.array(out), np.array(sample_rgb_image))


class TestRandomZoom:
    def test_output_size_preserved(self, sample_rgb_image):
        from src.data.transforms import RandomZoom

        tfm = RandomZoom(factor=0.10)
        out = tfm(sample_rgb_image)
        assert out.size == sample_rgb_image.size

    def test_factor_zero_no_change(self, sample_rgb_image):
        from src.data.transforms import RandomZoom

        tfm = RandomZoom(factor=0.0)
        out = tfm(sample_rgb_image)
        assert out.size == sample_rgb_image.size


class TestRandomShift:
    def test_output_size_preserved(self, sample_rgb_image):
        from src.data.transforms import RandomShift

        tfm = RandomShift(fraction=0.10)
        out = tfm(sample_rgb_image)
        assert out.size == sample_rgb_image.size


class TestAugmentationPipeline:
    def test_output_is_pil(self, sample_rgb_image):
        from src.data.transforms import AugmentationPipeline

        pipeline = AugmentationPipeline(target_size=(50, 50))
        out = pipeline(sample_rgb_image)
        assert isinstance(out, Image.Image)

    def test_output_size(self, sample_rgb_image):
        from src.data.transforms import AugmentationPipeline

        pipeline = AugmentationPipeline(target_size=(50, 50))
        out = pipeline(sample_rgb_image)
        assert out.size == (50, 50)


class TestGrayscalePreprocessor:
    def test_output_tensor_shape(self, sample_rgb_image):
        from src.data.transforms import GrayscalePreprocessor

        tfm = GrayscalePreprocessor(target_size=(50, 50))
        out = tfm(sample_rgb_image)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (1, 50, 50)

    def test_output_normalized_range(self, sample_rgb_image):
        from src.data.transforms import GrayscalePreprocessor

        tfm = GrayscalePreprocessor(target_size=(50, 50), mean=0.5, std=0.5)
        out = tfm(sample_rgb_image)
        # Normalize(0.5, 0.5) → range [-1, 1]
        assert out.min() >= -1.0 - 1e-5
        assert out.max() <= 1.0 + 1e-5

    def test_with_augmentation(self, sample_rgb_image):
        from src.data.transforms import GrayscalePreprocessor, AugmentationPipeline

        aug = AugmentationPipeline(target_size=(50, 50))
        tfm = GrayscalePreprocessor(target_size=(50, 50), augmentation=aug)
        out = tfm(sample_rgb_image)
        assert out.shape == (1, 50, 50)


class TestColorPreprocessor:
    def test_output_is_ndarray(self, sample_rgb_image):
        from src.data.transforms import ColorPreprocessor

        tfm = ColorPreprocessor(target_size=(224, 224))
        out = tfm(sample_rgb_image)
        assert isinstance(out, np.ndarray)
        assert out.shape == (224, 224, 3)
        assert out.dtype == np.uint8


class TestGetTransforms:
    def test_train_has_augmentation(self):
        from src.data.transforms import get_transforms

        cfg_aug = {"enabled": True, "salt_and_pepper": {"enabled": True, "prob": 0.05}}
        tfms = get_transforms("train", cfg_augmentation=cfg_aug)
        assert tfms["grayscale"].augmentation is not None

    def test_val_no_augmentation(self):
        from src.data.transforms import get_transforms

        cfg_aug = {"enabled": True}
        tfms = get_transforms("val", cfg_augmentation=cfg_aug)
        assert tfms["grayscale"].augmentation is None

    def test_landmarks_adds_color_key(self):
        from src.data.transforms import get_transforms

        tfms = get_transforms("train", use_landmarks=True)
        assert "color" in tfms

    def test_no_landmarks_no_color_key(self):
        from src.data.transforms import get_transforms

        tfms = get_transforms("train", use_landmarks=False)
        assert "color" not in tfms


# ===========================================================================
# Tests: Dataset
# ===========================================================================


class TestASLDataset:
    def test_build_datasets_returns_three_splits(self, cfg_data_small):
        from src.data.dataset import build_datasets

        datasets = build_datasets(cfg_data_small)
        assert set(datasets.keys()) == {"train", "val", "test"}

    def test_dataset_len_nonzero(self, cfg_data_small):
        from src.data.dataset import build_datasets

        datasets = build_datasets(cfg_data_small)
        for split, ds in datasets.items():
            assert len(ds) > 0, f"Split '{split}' rỗng"

    def test_split_ratio_approx(self, cfg_data_small):
        from src.data.dataset import build_datasets

        datasets = build_datasets(cfg_data_small)
        total = sum(len(ds) for ds in datasets.values())
        train_pct = len(datasets["train"]) / total
        assert 0.65 <= train_pct <= 0.75, f"Train ratio lệch: {train_pct:.2f}"

    def test_sample_has_grayscale_and_label(self, cfg_data_small):
        from src.data.dataset import build_datasets

        datasets = build_datasets(cfg_data_small)
        sample = datasets["train"][0]
        assert "grayscale" in sample
        assert "label" in sample
        assert isinstance(sample["grayscale"], torch.Tensor)
        assert sample["grayscale"].shape == (1, 50, 50)
        assert isinstance(sample["label"], int)

    def test_label_in_valid_range(self, cfg_data_small):
        from src.data.dataset import build_datasets

        datasets = build_datasets(cfg_data_small)
        n_classes = len(cfg_data_small["small"]["classes"])
        for split, ds in datasets.items():
            for _, lbl in zip(range(min(20, len(ds))), ds.labels):
                assert 0 <= lbl < n_classes, f"Label {lbl} out of range"

    def test_dual_input_has_color_key(self, cfg_data_small):
        from src.data.dataset import build_datasets

        cfg = cfg_data_small.copy()
        datasets = build_datasets(
            cfg,
            cfg_model={
                "data": {"landmarks_enabled": True, "augmentation_enabled": False}
            },
        )
        sample = datasets["train"][0]
        assert "color" in sample
        assert isinstance(sample["color"], np.ndarray)
        assert sample["color"].shape == (224, 224, 3)

    def test_class_distribution_keys(self, cfg_data_small):
        from src.data.dataset import build_datasets

        datasets = build_datasets(cfg_data_small)
        dist = datasets["train"].class_distribution()
        assert set(dist.keys()) == set(cfg_data_small["small"]["classes"])


# ===========================================================================
# Tests: DataLoader
# ===========================================================================


class TestDataLoader:
    def test_batch_shape_grayscale(self, cfg_data_small):
        from src.data.dataset import build_datasets
        from src.data.dataloader import build_dataloaders

        datasets = build_datasets(cfg_data_small)
        loaders = build_dataloaders(
            datasets,
            cfg_training={"batch_size": 4, "num_workers": 0, "pin_memory": False},
        )
        batch = next(iter(loaders["val"]))
        assert batch["grayscale"].shape[1:] == (1, 50, 50)
        assert batch["label"].dtype == torch.long

    def test_batch_dual_input_color_is_list(self, cfg_data_small):
        from src.data.dataset import build_datasets
        from src.data.dataloader import build_dataloaders

        datasets = build_datasets(
            cfg_data_small,
            cfg_model={
                "data": {"landmarks_enabled": True, "augmentation_enabled": False}
            },
        )
        loaders = build_dataloaders(
            datasets,
            cfg_training={"batch_size": 4, "num_workers": 0, "pin_memory": False},
        )
        batch = next(iter(loaders["val"]))
        assert "color" in batch
        assert isinstance(batch["color"], list)
        assert isinstance(batch["color"][0], np.ndarray)

    def test_train_loader_shuffles(self, cfg_data_small):
        """Kiểm tra label order khác nhau giữa 2 epoch (shuffle=True)."""
        from src.data.dataset import build_datasets
        from src.data.dataloader import build_dataloaders

        datasets = build_datasets(cfg_data_small)
        loaders = build_dataloaders(
            datasets,
            cfg_training={"batch_size": 4, "num_workers": 0, "pin_memory": False},
        )
        labels_epoch1 = [b["label"].tolist() for b in loaders["train"]]
        labels_epoch2 = [b["label"].tolist() for b in loaders["train"]]
        # Với dataset đủ lớn, 2 epoch nên có thứ tự khác nhau
        assert labels_epoch1 != labels_epoch2 or len(datasets["train"]) < 8
