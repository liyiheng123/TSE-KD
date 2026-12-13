"""Leave-one-structure-out objectives; preserve the full experiment's RNG order."""
import torch
from torch.nn import functional as F

from .tri_distillation import TriDistillationLoss


class StructuralAblationLoss(TriDistillationLoss):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.image_cosine_weight:
            raise ValueError('these ablations use image affinity only')
        # Construct both projectors before freezing them, preserving random
        # draws before student initialization relative to the completed full run.
        if not self.micro_weight:
            self.micro.requires_grad_(False)

    def forward(self, student, target, teacher, student_features, teacher_features):
        if student.ndim != 2 or student.shape != target.shape or teacher.shape != target.shape:
            raise ValueError('matching [batch,horizon] outputs are required')
        student, teacher = student.float(), teacher.detach().float()
        valid = torch.isfinite(target)
        safe_target = torch.where(valid, target, student.detach())
        true = (F.huber_loss(student, safe_target, delta=self.huber_delta, reduction='none')
                * valid).sum() / valid.sum().clamp_min(1) / self.point_scale
        kd_valid = valid & torch.isfinite(teacher)
        safe_teacher = torch.where(kd_valid, teacher, student.detach())
        confidence = self.reliability(safe_teacher, safe_target) * kd_valid
        raad = ((student - safe_teacher).square() * confidence).sum() / kd_valid.sum().clamp_min(1) / self.output_mse_scale
        zero = student.sum() * 0
        image_relation = zero
        if self.image_relation_weight:
            s_image = F.normalize(student_features['image'].float(), dim=-1)
            t_image = F.normalize(teacher_features['image'].detach().float(), dim=-1)
            image_relation = F.mse_loss(s_image @ s_image.T, t_image @ t_image.T)
        image_ot = ghi_ot = zero
        if self.micro_weight:
            image_ot = self.micro['image'](student_features['image_tokens'], teacher_features['image_tokens'])
            ghi_ot = self.micro['ghi'](student_features['ghi_tokens'], teacher_features['ghi_tokens'])
        micro = (image_ot + ghi_ot) / 2
        total = true + self.output_weight * raad + self.image_relation_weight * image_relation + self.micro_weight * micro
        return dict(loss=total, true=true, raad=raad, image_cosine=zero,
                    image_relation=image_relation, micro=micro, image_ot=image_ot, ghi_ot=ghi_ot,
                    confidence_mean=confidence.sum() / kd_valid.sum().clamp_min(1),
                    confidence_low_fraction=((confidence < .1) & kd_valid).sum() / kd_valid.sum().clamp_min(1))
