"""Batch-distribution distillation for image and GHI branch representations."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class HeadDistributionLoss(nn.Module):
    """Mean RBF MMD squared over the two normalized branch representations.

    ``image`` and ``temporal`` are the image and GHI branch vectors before
    fusion. Each branch compares the batch distributions, independent of the
    ordering of teacher samples. Teacher features are always detached.
    """

    def __init__(self, bandwidth: float = 1.) -> None:
        super().__init__()
        if not math.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("bandwidth must be finite and positive")
        self.bandwidth = float(bandwidth)

    def _kernel(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        squared_distance = (
            left.square().sum(dim=1, keepdim=True)
            + right.square().sum(dim=1).unsqueeze(0)
            - 2 * left @ right.T
        ).clamp_min(0)
        return torch.exp(-squared_distance / (2 * self.bandwidth ** 2))

    def _branch_loss(self, student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        if (student.ndim != 2 or teacher.ndim != 2
                or student.shape[1] != teacher.shape[1]
                or min(*student.shape, *teacher.shape) == 0):
            raise ValueError("branch features require non-empty [batch, matching feature dimension] tensors")
        with torch.autocast(student.device.type, enabled=False):
            student = F.normalize(student.float(), dim=-1)
            teacher = F.normalize(teacher.detach().float(), dim=-1)
            mmd = (self._kernel(student, student).mean()
                   + self._kernel(teacher, teacher).mean()
                   - 2 * self._kernel(student, teacher).mean())
            return mmd.clamp_min(0)

    def forward(self, student_features: dict[str, torch.Tensor],
                teacher_features: dict[str, torch.Tensor], return_details: bool = False):
        details = {
            "image": self._branch_loss(student_features["image"], teacher_features["image"]),
            "ghi": self._branch_loss(student_features["temporal"], teacher_features["temporal"]),
        }
        value = (details["image"] + details["ghi"]) / 2
        return (value, details) if return_details else value
