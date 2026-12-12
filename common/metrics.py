from __future__ import annotations

import numpy as np
import torch


class SegmentationMetrics:
    def __init__(self, num_classes: int = 4):
        self.num_classes = num_classes
        self.matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        pred = prediction.detach().cpu().numpy().reshape(-1)
        true = target.detach().cpu().numpy().reshape(-1)
        valid = (true >= 0) & (true < self.num_classes)
        encoded = self.num_classes * true[valid] + pred[valid]
        self.matrix += np.bincount(encoded, minlength=self.num_classes**2).reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict[str, object]:
        cm = self.matrix.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(0) - tp
        fn = cm.sum(1) - tp
        iou = np.divide(tp, tp + fp + fn, out=np.zeros_like(tp), where=(tp + fp + fn) > 0)
        f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) > 0)
        oa = float(tp.sum() / cm.sum()) if cm.sum() else 0.0
        return {
            "oa": oa,
            "iou": iou.tolist(),
            "f1": f1.tolist(),
            "miou_all": float(iou.mean()),
            "mf1_all": float(f1.mean()),
            "miou_vegetation": float(iou[:3].mean()),
            "mf1_vegetation": float(f1[:3].mean()),
            "confusion_matrix": self.matrix.tolist(),
        }
