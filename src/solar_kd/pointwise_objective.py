"""Distance-weighted spatial KD, original head matching and head distributions.

Spatial correspondences stay fixed at every selected visual stage; locations
with larger cosine error receive greater correction weight. The two temporal
branches retain the original 3-to-4 Micro-OT matching. Their aggregated head
vectors additionally receive an RBF-MMD distribution loss across samples.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .head_distribution import HeadDistributionLoss
from .pointwise_distillation import MultiScaleSpatialLoss, PointwiseSpatialLoss, SPATIAL_STAGES
from .tri_distillation import MicroOT


class PointwiseDistillationLoss(nn.Module):
    """Combine weighted three-stage spatial alignment and two head KD losses."""

    def __init__(self, point_scale, output_mse_scale, reliability_scale,
                 huber_delta=25., output_weight=1., image_relation_weight=.05,
                 spatial_weight=.1, head_matching_weight=.1,
                 head_distribution_weight=.1, student_channels=(24, 48, 576),
                 teacher_channels=(384, 384, 384), spatial_temperature=.1,
                 spatial_stage_weights=(1., 1., 1.), temporal_dim=128,
                 latent_tokens=3, sinkhorn_epsilon=.1, sinkhorn_iterations=20,
                 distribution_bandwidth=1., fpn_channels=None,
                 fusion_alignment_weight=0., prediction_alignment_weight=0.):
        super().__init__()
        scale = torch.as_tensor(reliability_scale, dtype=torch.float32)
        if point_scale <= 0 or output_mse_scale <= 0 or not torch.all(scale > 0):
            raise ValueError("training-only loss scales must be positive")
        self.point_scale = point_scale
        self.output_mse_scale = output_mse_scale
        self.huber_delta = huber_delta
        self.output_weight = output_weight
        self.image_relation_weight = image_relation_weight
        self.spatial_weight = spatial_weight
        self.head_matching_weight = head_matching_weight
        self.head_distribution_weight = head_distribution_weight
        self.fusion_alignment_weight = fusion_alignment_weight
        self.prediction_alignment_weight = prediction_alignment_weight
        self.register_buffer("reliability_scale", scale)
        self.fused_spatial = fpn_channels is not None
        if self.fused_spatial:
            self.spatial = PointwiseSpatialLoss(fpn_channels, teacher_channels[-1], spatial_temperature)
        else:
            self.spatial = MultiScaleSpatialLoss(
                student_channels, teacher_channels, spatial_temperature, spatial_stage_weights
            )
        self.micro = nn.ModuleDict({name: MicroOT(
            temporal_dim, temporal_dim, latent_tokens, sinkhorn_epsilon, sinkhorn_iterations
        ) for name in ("image", "ghi")})
        self.distribution = HeadDistributionLoss(distribution_bandwidth)

    def forward(self, student, target, teacher, student_features, teacher_features):
        if student.ndim != 2 or student.shape != target.shape or teacher.shape != target.shape:
            raise ValueError("matching [batch,horizon] prediction shapes are required")
        student, teacher = student.float(), teacher.detach().float()
        valid = torch.isfinite(target)
        safe_target = torch.where(valid, target, student.detach())
        true = (
            F.huber_loss(student, safe_target, delta=self.huber_delta, reduction="none")
            * valid
        ).sum() / valid.sum().clamp_min(1) / self.point_scale
        kd_valid = valid & torch.isfinite(teacher)
        safe_teacher = torch.where(kd_valid, teacher, student.detach())
        confidence = torch.exp(
            -(safe_teacher - safe_target.detach()).abs() / self.reliability_scale
        ) * kd_valid
        raad = (
            (student - safe_teacher).square() * confidence
        ).sum() / kd_valid.sum().clamp_min(1) / self.output_mse_scale
        zero = student.sum() * 0
        image_relation = zero
        if self.image_relation_weight:
            s_image = F.normalize(student_features["image"].float(), dim=-1)
            t_image = F.normalize(teacher_features["image"].detach().float(), dim=-1)
            image_relation = F.mse_loss(s_image @ s_image.T, t_image @ t_image.T)
        image_spatial = zero
        spatial_layers = {} if self.fused_spatial else dict.fromkeys(SPATIAL_STAGES, zero)
        if self.spatial_weight and self.fused_spatial:
            image_spatial = self.spatial(student_features["image_spatial"], teacher_features["image_spatial"])
        elif self.spatial_weight:
            image_spatial, spatial_layers = self.spatial(
                student_features["image_spatial_layers"], teacher_features["image_spatial_layers"],
                return_details=True,
            )
        image_ot = ghi_ot = zero
        if self.head_matching_weight:
            image_ot = self.micro["image"](
                student_features["image_tokens"], teacher_features["image_tokens"]
            )
            ghi_ot = self.micro["ghi"](
                student_features["ghi_tokens"], teacher_features["ghi_tokens"]
            )
        head_matching = (image_ot + ghi_ot) / 2
        head_distribution = zero
        distribution_layers = {"image": zero, "ghi": zero}
        if self.head_distribution_weight:
            head_distribution, distribution_layers = self.distribution(
                student_features, teacher_features, return_details=True,
            )
        total = (true + self.output_weight * raad
                 + self.image_relation_weight * image_relation
                 + self.spatial_weight * image_spatial
                 + self.head_matching_weight * head_matching
                 + self.head_distribution_weight * head_distribution)
        extra = {}
        if self.fusion_alignment_weight:
            fusion_alignment = F.mse_loss(
                student_features["fusion"].float(), teacher_features["fusion"].detach().float()
            )
            total = total + self.fusion_alignment_weight * fusion_alignment
            extra["fusion_alignment"] = fusion_alignment
        if self.prediction_alignment_weight:
            prediction_alignment = (
                (student - safe_teacher).square() * kd_valid
            ).sum() / kd_valid.sum().clamp_min(1) / self.output_mse_scale
            total = total + self.prediction_alignment_weight * prediction_alignment
            extra["prediction_alignment"] = prediction_alignment
        return dict(loss=total, true=true, raad=raad, image_relation=image_relation,
                    image_spatial=image_spatial,
                    **{f"spatial_{key}": value for key, value in spatial_layers.items()},
                    head_matching=head_matching, image_ot=image_ot, ghi_ot=ghi_ot,
                    head_distribution=head_distribution,
                    **{f"{key}_distribution": value for key, value in distribution_layers.items()},
                    confidence_mean=confidence.sum() / kd_valid.sum().clamp_min(1), **extra)
