"""Controlled supervised objective and softened, output-only RAAD."""
import torch
from torch.nn import functional as F

from .tri_distillation_ablation import StructuralAblationLoss


class NRMSEControlLoss(StructuralAblationLoss):
    def __init__(self, *, gt_mse_weight=0., reliability_multiplier=2., **kwargs):
        if not 0 <= gt_mse_weight <= 1 or reliability_multiplier <= 0:
            raise ValueError('invalid mixture or reliability multiplier')
        super().__init__(**kwargs)
        if self.image_relation_weight or self.micro_weight:
            raise ValueError('this experiment uses output KD only')
        self.gt_mse_weight = float(gt_mse_weight)
        # No RNG draws: all groups retain the historical constructor ordering.
        self.reliability_scale.mul_(reliability_multiplier)

    def forward(self, student, target, teacher, student_features, teacher_features):
        if student.ndim != 2 or student.shape != target.shape or teacher.shape != target.shape:
            raise ValueError('matching [batch,horizon] outputs are required')
        student = student.float()
        valid = torch.isfinite(target)
        safe_target = torch.where(valid, target, student.detach())
        count = valid.sum().clamp_min(1)
        huber = (F.huber_loss(student, safe_target, delta=self.huber_delta, reduction='none')
                 * valid).sum() / count / self.point_scale
        mse = ((student - safe_target).square() * valid).sum() / count / self.output_mse_scale
        true = (1 - self.gt_mse_weight) * huber + self.gt_mse_weight * mse
        zero = student.sum() * 0
        raad = confidence_mean = confidence_low = zero
        if self.output_weight:
            teacher = teacher.detach().float()
            kd_valid = valid & torch.isfinite(teacher)
            safe_teacher = torch.where(kd_valid, teacher, student.detach())
            confidence = self.reliability(safe_teacher, safe_target) * kd_valid
            kd_count = kd_valid.sum().clamp_min(1)
            raad = ((student - safe_teacher).square() * confidence).sum() / kd_count / self.output_mse_scale
            confidence_mean = confidence.sum() / kd_count
            confidence_low = ((confidence < .1) & kd_valid).sum() / kd_count
        return dict(loss=true + self.output_weight * raad, true=true, huber=huber, mse=mse,
                    raad=raad, image_cosine=zero, image_relation=zero,
                    micro=zero, image_ot=zero, ghi_ot=zero,
                    confidence_mean=confidence_mean, confidence_low_fraction=confidence_low)
