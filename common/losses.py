from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_bce_with_logits(logits: torch.Tensor, target_value: float, mask: torch.Tensor | None = None) -> torch.Tensor:
    target = torch.full_like(logits, target_value)
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    if mask is None:
        return loss.mean()
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    if mask.shape[-2:] != logits.shape[-2:]:
        mask = F.interpolate(mask.float(), size=logits.shape[-2:], mode="nearest")
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def class_balanced_pseudo_labels(
    probabilities: torch.Tensor, keep_ratio: float, ignore_index: int = 255
) -> tuple[torch.Tensor, list[float]]:
    confidence, prediction = probabilities.max(dim=1)
    pseudo = torch.full_like(prediction, ignore_index)
    thresholds: list[float] = []
    for cls in range(probabilities.shape[1]):
        selected = prediction == cls
        values = confidence[selected]
        if values.numel() == 0:
            thresholds.append(1.0)
            continue
        quantile = max(0.0, min(1.0, 1.0 - keep_ratio))
        threshold = torch.quantile(values.float(), quantile).to(confidence.dtype)
        pseudo[selected & (confidence >= threshold)] = cls
        thresholds.append(float(threshold.detach().cpu()))
    return pseudo, thresholds
