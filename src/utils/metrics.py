"""
metrics.py
==========
Các metrics đánh giá cho ASL Sign Language Recognition.

Metrics theo paper (Section 5):
    - Overall Accuracy: % mẫu phân loại đúng
    - Precision per class: TP_i / (TP_i + FP_i)
    - Recall per class:    TP_i / (TP_i + FN_i)
    - F1 Score per class:  2 * (P_i * R_i) / (P_i + R_i)

Sử dụng:
    >>> from src.utils.metrics import MetricTracker
    >>> tracker = MetricTracker(num_classes=24, class_names=ASL_CLASSES)
    >>> tracker.update(preds, labels)
    >>> print(tracker.accuracy())
    >>> report = tracker.classification_report()
"""

from typing import Dict, List, Optional

import numpy as np
import torch


class MetricTracker:
    """
    Tích lũy predictions và labels qua nhiều batch,
    sau đó tính toán các metrics tổng hợp.

    Args:
        num_classes (int): Số lớp phân loại. Default 24.
        class_names (List[str] | None): Tên các class để hiển thị trong report.
    """

    def __init__(
        self,
        num_classes: int = 24,
        class_names: Optional[List[str]] = None,
    ):
        self.num_classes = num_classes
        self.class_names = class_names or [str(i) for i in range(num_classes)]
        self.reset()

    def reset(self) -> None:
        """Xóa toàn bộ dữ liệu đã tích lũy."""
        self.all_preds: List[int] = []
        self.all_labels: List[int] = []

    def update(self, preds: torch.Tensor, labels: torch.Tensor) -> None:
        """
        Thêm predictions và labels từ 1 batch.

        Args:
            preds: Tensor logits (B, num_classes) hoặc predicted indices (B,).
            labels: Tensor ground truth indices (B,).
        """
        # Nếu preds là logits → lấy argmax
        if preds.dim() > 1:
            preds = preds.argmax(dim=1)

        self.all_preds.extend(preds.cpu().tolist())
        self.all_labels.extend(labels.cpu().tolist())

    def accuracy(self) -> float:
        """Tính overall accuracy."""
        if len(self.all_preds) == 0:
            return 0.0
        correct = sum(p == l for p, l in zip(self.all_preds, self.all_labels))
        return correct / len(self.all_preds)

    def confusion_matrix(self) -> np.ndarray:
        """
        Tính confusion matrix (num_classes × num_classes).

        cm[i][j] = số mẫu thuộc class i nhưng được predict là class j.
        """
        cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        for true, pred in zip(self.all_labels, self.all_preds):
            cm[true][pred] += 1
        return cm

    def classification_report(self) -> Dict[str, Dict[str, float]]:
        """
        Tính Precision, Recall, F1 cho từng class + Total.

        Returns:
            Dict với key = tên class (và "Total"),
                 value = {"precision": float, "recall": float, "f1": float, "support": int}
        """
        cm = self.confusion_matrix()
        report: Dict[str, Dict[str, float]] = {}

        total_tp = 0
        total_support = 0

        for i, cls_name in enumerate(self.class_names):
            tp = cm[i][i]
            fp = cm[:, i].sum() - tp  # Cột i trừ diagonal
            fn = cm[i, :].sum() - tp  # Hàng i trừ diagonal
            support = cm[i, :].sum()  # Tổng mẫu thật của class i

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )

            report[cls_name] = {
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "support": int(support),
            }

            total_tp += tp
            total_support += support

        # Total (macro average)
        n = self.num_classes
        avg_precision = sum(r["precision"] for r in report.values()) / n
        avg_recall = sum(r["recall"] for r in report.values()) / n
        avg_f1 = sum(r["f1"] for r in report.values()) / n

        report["Total"] = {
            "precision": round(avg_precision, 4),
            "recall": round(avg_recall, 4),
            "f1": round(avg_f1, 4),
            "support": int(total_support),
        }

        return report

    def print_report(self) -> None:
        """In classification report dạng bảng giống Table 2, 4 trong paper."""
        report = self.classification_report()
        header = f"{'Class':<8} {'Precision':>10} {'Recall':>10} {'F1 Score':>10} {'Support':>10}"
        print(header)
        print("─" * len(header))

        for cls_name in self.class_names:
            r = report[cls_name]
            print(
                f"{cls_name:<8} {r['precision']:>10.2f} {r['recall']:>10.2f} "
                f"{r['f1']:>10.2f} {r['support']:>10d}"
            )

        print("─" * len(header))
        t = report["Total"]
        print(
            f"{'Total':<8} {t['precision']:>10.2f} {t['recall']:>10.2f} "
            f"{t['f1']:>10.2f} {t['support']:>10d}"
        )
