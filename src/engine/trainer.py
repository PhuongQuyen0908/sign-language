"""
trainer.py
==========
Training loop cho ASL Sign Language Recognition.

Hỗ trợ:
    - SimpleCNN, BaselineCNN: single input (grayscale)
    - CompleteModel: dual input (grayscale + landmarks)

Flow mỗi epoch:
    1. Train phase: forward → loss → backward → optimizer step
    2. Validation phase: forward → tính loss + accuracy (no grad)
    3. Log metrics + lưu checkpoint nếu cần

Sử dụng:
    >>> from src.engine.trainer import Trainer
    >>> trainer = Trainer(model, train_loader, val_loader, criterion, optimizer, cfg)
    >>> history = trainer.fit()
"""

import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from src.utils.metrics import MetricTracker


class Trainer:
    """
    Training loop manager.

    Args:
        model (nn.Module): Model cần train (SimpleCNN / BaselineCNN / CompleteModel).
        train_loader (DataLoader): DataLoader cho tập train.
        val_loader (DataLoader): DataLoader cho tập validation.
        criterion (nn.Module): Loss function.
        optimizer (Optimizer): Optimizer (Adam).
        device (torch.device): Device để train.
        epochs (int): Số epoch. Default 10.
        checkpoint_dir (str | None): Thư mục lưu checkpoint. None = không lưu.
        logger: Logger instance. None = print.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: Optimizer,
        device: torch.device,
        epochs: int = 10,
        checkpoint_dir: Optional[str] = None,
        logger=None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.epochs = epochs
        self.logger = logger
        self.checkpoint_dir = checkpoint_dir

        if checkpoint_dir:
            Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    def _log(self, msg: str) -> None:
        if self.logger:
            self.logger.info(msg)
        else:
            print(msg)

    def _prepare_batch(self, batch: dict) -> dict:
        """
        Chuyển batch data lên device.

        Xử lý:
            - grayscale (Tensor) → device
            - label (Tensor) → device
            - landmarks (Tensor, nếu có) → device
            - color (List[ndarray]) → giữ nguyên (dùng cho MediaPipe, không lên GPU)
        """
        prepared = {}
        for key, val in batch.items():
            if isinstance(val, torch.Tensor):
                prepared[key] = val.to(self.device, non_blocking=True)
            else:
                prepared[key] = val  # color arrays giữ nguyên
        return prepared

    def _forward(self, batch: dict) -> torch.Tensor:
        """
        Forward pass — tự động xử lý single-input vs dual-input.

        SimpleCNN / BaselineCNN: model(grayscale=...)
        CompleteModel: model(grayscale=..., landmarks=...)
        """
        grayscale = batch["grayscale"]

        if "landmarks" in batch:
            return self.model(grayscale=grayscale, landmarks=batch["landmarks"])
        else:
            return self.model(grayscale=grayscale)

    def _train_one_epoch(self) -> Dict[str, float]:
        """Chạy 1 epoch training. Trả về dict {'loss': ..., 'accuracy': ...}."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in self.train_loader:
            batch = self._prepare_batch(batch)
            labels = batch["label"]

            # Forward
            logits = self._forward(batch)
            loss = self.criterion(logits, labels)

            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Thống kê
            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        return {
            "loss": total_loss / total,
            "accuracy": correct / total * 100,
        }

    @torch.no_grad()
    def _validate(self) -> Dict[str, float]:
        """Chạy validation. Trả về dict {'loss': ..., 'accuracy': ...}."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in self.val_loader:
            batch = self._prepare_batch(batch)
            labels = batch["label"]

            logits = self._forward(batch)
            loss = self.criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        return {
            "loss": total_loss / total,
            "accuracy": correct / total * 100,
        }

    def _save_checkpoint(self, epoch: int, val_acc: float) -> None:
        """Lưu model checkpoint."""
        if not self.checkpoint_dir:
            return
        path = Path(self.checkpoint_dir) / f"epoch_{epoch:03d}_acc_{val_acc:.2f}.pth"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "val_accuracy": val_acc,
            },
            path,
        )
        self._log(f"  Checkpoint saved: {path.name}")

    def fit(self) -> Dict[str, List[float]]:
        """
        Chạy toàn bộ training loop.

        Returns:
            history: Dict với keys:
                "train_loss", "train_accuracy",
                "val_loss", "val_accuracy"
            Mỗi key chứa list giá trị qua từng epoch.
            Dùng để vẽ đồ thị loss/accuracy (Appendix 12-17 trong paper).
        """
        history = {
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
        }

        self._log(f"Bắt đầu training — {self.epochs} epochs")
        self._log(f"Device: {self.device}")
        self._log(
            f"Train batches: {len(self.train_loader)}, Val batches: {len(self.val_loader)}"
        )
        self._log("─" * 60)

        best_val_acc = 0.0

        for epoch in range(1, self.epochs + 1):
            start = time.time()

            # Train
            train_metrics = self._train_one_epoch()

            # Validate
            val_metrics = self._validate()

            elapsed = time.time() - start

            # Lưu history
            history["train_loss"].append(train_metrics["loss"])
            history["train_accuracy"].append(train_metrics["accuracy"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_accuracy"].append(val_metrics["accuracy"])

            # Log
            self._log(
                f"Epoch {epoch:>2}/{self.epochs} "
                f"│ Train Loss: {train_metrics['loss']:.4f}  Acc: {train_metrics['accuracy']:.2f}% "
                f"│ Val Loss: {val_metrics['loss']:.4f}  Acc: {val_metrics['accuracy']:.2f}% "
                f"│ {elapsed:.1f}s"
            )

            # Save best checkpoint
            if val_metrics["accuracy"] > best_val_acc:
                best_val_acc = val_metrics["accuracy"]
                self._save_checkpoint(epoch, best_val_acc)

        self._log("─" * 60)
        self._log(f"Training hoàn tất — Best Val Accuracy: {best_val_acc:.2f}%")

        return history
