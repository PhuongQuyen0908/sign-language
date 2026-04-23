"""
evaluator.py
============
Đánh giá model trên tập test.

Chức năng:
    - Tính overall accuracy (test accuracy)
    - In classification report: Precision, Recall, F1 per class (Table 2, 4)
    - Tính confusion matrix (Figure 5, 8, 11)

Sử dụng:
    >>> from src.engine.evaluator import Evaluator
    >>> evaluator = Evaluator(model, test_loader, device)
    >>> results = evaluator.evaluate()
    >>> evaluator.print_report()
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.metrics import MetricTracker


class Evaluator:
    """
    Đánh giá model trên 1 DataLoader (thường là test set).

    Args:
        model (nn.Module): Model đã train.
        dataloader (DataLoader): DataLoader cho tập cần evaluate.
        device (torch.device): Device.
        class_names (list | None): Tên class cho report.
        logger: Logger instance. None = print.
    """

    def __init__(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        device: torch.device,
        class_names: Optional[list] = None,
        logger=None,
    ):
        self.model = model.to(device)
        self.dataloader = dataloader
        self.device = device
        self.logger = logger

        num_classes = 24
        self.tracker = MetricTracker(
            num_classes=num_classes,
            class_names=class_names,
        )

    def _log(self, msg: str) -> None:
        if self.logger:
            self.logger.info(msg)
        else:
            print(msg)

    def _prepare_batch(self, batch: dict) -> dict:
        prepared = {}
        for key, val in batch.items():
            if isinstance(val, torch.Tensor):
                prepared[key] = val.to(self.device, non_blocking=True)
            else:
                prepared[key] = val
        return prepared

    def _forward(self, batch: dict) -> torch.Tensor:
        grayscale = batch["grayscale"]
        if "landmarks" in batch:
            return self.model(grayscale=grayscale, landmarks=batch["landmarks"])
        else:
            return self.model(grayscale=grayscale)

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """
        Chạy evaluation, trả về dict metrics.

        Returns:
            {"accuracy": float, "report": dict, "confusion_matrix": ndarray}
        """
        self.model.eval()
        self.tracker.reset()

        for batch in self.dataloader:
            batch = self._prepare_batch(batch)
            labels = batch["label"]
            logits = self._forward(batch)
            self.tracker.update(logits, labels)

        accuracy = self.tracker.accuracy()
        report = self.tracker.classification_report()
        cm = self.tracker.confusion_matrix()

        self._log(f"Test Accuracy: {accuracy * 100:.2f}%")

        return {
            "accuracy": accuracy,
            "report": report,
            "confusion_matrix": cm,
        }

    def print_report(self) -> None:
        """In classification report dạng bảng."""
        self.tracker.print_report()
