"""Image structure + DSD-inspired temporal Micro-OT + reliability-aware outputs.

DSD reference: jyh0526/DSD, commit 050c40045a834c5b523d6aa76e42ff86f5df4709,
exp/exp_hetero_dsd.py. Uses its cosine transport cost, uniform token marginals,
latent projector and exponential teacher-error gate. Sinkhorn is evaluated in
log space/FP32 here; physical-unit output errors use a training-only scale.
"""
import torch
from torch import nn
from torch.nn import functional as F


class TemporalFeatureCapture:
    """Expose existing activations without changing a model or its state dict."""
    def __init__(self, model, role):
        self.model, self.role = model, role
        self.values, self.handles = {}, []
        for key, branch in [('image_tokens', model.image_temporal),
                            ('ghi_tokens', model.temporal_encoder)]:
            module = branch.encoder if role == 'teacher' else branch.lmpnet
            self.handles.append(module.register_forward_hook(self._hook(key)))

    def _hook(self, key):
        def capture(module, inputs, output):
            # Teacher: [B, historical time, D]. Student: LMP [B, channel, D].
            self.values[key] = output if self.role == 'teacher' else output[1]
        return capture

    def __call__(self, images, history):
        self.values.clear()
        prediction, features = self.model(images, history)
        features = {**features, **self.values}
        self.values.clear()
        return prediction, features

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.values.clear()


def cosine_transport(student, teacher, epsilon=.1, iterations=20, return_plan=False):
    """Within-sample OT; independent plans for [B,K,D] and [B,P,D], K may != P."""
    if student.ndim != 3 or teacher.ndim != 3 or student.shape[0] != teacher.shape[0] or student.shape[2] != teacher.shape[2]:
        raise ValueError('OT requires [B,K,D] and [B,P,D]')
    if epsilon <= 0 or iterations < 1:
        raise ValueError('invalid Sinkhorn parameters')
    # Explicitly disable surrounding BF16 autocast for the transport solver.
    with torch.autocast(student.device.type, enabled=False):
        x = F.normalize(student.float(), dim=-1)
        y = F.normalize(teacher.detach().float(), dim=-1)
        cost = (1 - x @ y.transpose(1, 2)).clamp(0, 2)
        log_kernel = -cost / epsilon
        log_mu = cost.new_tensor(1 / student.shape[1]).log()
        log_nu = cost.new_tensor(1 / teacher.shape[1]).log()
        log_u = torch.zeros_like(cost[:, :, 0])
        log_v = torch.zeros_like(cost[:, 0, :])
        for _ in range(iterations):
            log_u = log_mu - torch.logsumexp(log_kernel + log_v[:, None, :], dim=2)
            log_v = log_nu - torch.logsumexp(log_kernel + log_u[:, :, None], dim=1)
        plan = (log_u[:, :, None] + log_kernel + log_v[:, None, :]).exp()
        per_sample = (plan * cost).sum(dim=(1, 2))
    return (per_sample, plan) if return_plan else per_sample


class MicroOT(nn.Module):
    def __init__(self, student_dim=128, teacher_dim=128, latent_tokens=3,
                 epsilon=.1, iterations=20):
        super().__init__()
        self.tokens, self.dimension = latent_tokens, teacher_dim
        self.epsilon, self.iterations = epsilon, iterations
        width = teacher_dim * latent_tokens
        self.projector = nn.Sequential(nn.Linear(student_dim, width), nn.LayerNorm(width),
                                       nn.GELU(), nn.Linear(width, width))

    def forward(self, student_latent, teacher_time_tokens):
        # LMP channels (576 image channels or one GHI channel) have no direct
        # one-to-one correspondence with teacher time tokens. Pool channels,
        # then synthesize K latent tokens, following DSD's local projector.
        pooled = student_latent.float().mean(dim=1)
        local = self.projector(pooled).reshape(len(pooled), self.tokens, self.dimension)
        return cosine_transport(local, teacher_time_tokens, self.epsilon, self.iterations).mean()


class TriDistillationLoss(nn.Module):
    def __init__(self, point_scale, output_mse_scale, reliability_scale,
                 huber_delta=25., output_weight=1., image_cosine_weight=.1,
                 image_relation_weight=.05, micro_weight=.1,
                 gamma=1., latent_tokens=3, epsilon=.1, iterations=20,
                 student_dim=128, teacher_dim=128):
        super().__init__()
        if point_scale <= 0 or output_mse_scale <= 0 or any(x <= 0 for x in reliability_scale):
            raise ValueError('loss scales must be positive')
        self.point_scale, self.output_mse_scale = point_scale, output_mse_scale
        self.huber_delta, self.gamma = huber_delta, gamma
        self.output_weight = output_weight
        self.image_cosine_weight, self.image_relation_weight = image_cosine_weight, image_relation_weight
        self.micro_weight = micro_weight
        self.register_buffer('reliability_scale', torch.tensor(reliability_scale, dtype=torch.float32))
        self.micro = nn.ModuleDict({name: MicroOT(student_dim, teacher_dim, latent_tokens, epsilon, iterations)
                                    for name in ('image', 'ghi')})

    def reliability(self, teacher, target):
        # No batch renormalization or lower floor: unreliable teacher targets
        # really reduce the absolute KD strength for that sample and horizon.
        return torch.exp(-self.gamma * (teacher.detach().float() - target.detach()).abs()
                         / self.reliability_scale)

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
        s_image = F.normalize(student_features['image'].float(), dim=-1)
        t_image = F.normalize(teacher_features['image'].detach().float(), dim=-1)
        image_cosine = ((1 - (s_image * t_image).sum(dim=-1)).mean()
                        if self.image_cosine_weight else student.sum() * 0)
        # Reuse the project's normalized batch-affinity formula on image
        # features explicitly; do not silently substitute fusion relations.
        image_relation = F.mse_loss(s_image @ s_image.T, t_image @ t_image.T)
        image_ot = self.micro['image'](student_features['image_tokens'], teacher_features['image_tokens'])
        ghi_ot = self.micro['ghi'](student_features['ghi_tokens'], teacher_features['ghi_tokens'])
        micro = (image_ot + ghi_ot) / 2
        total = (true + self.output_weight * raad + self.image_cosine_weight * image_cosine
                 + self.image_relation_weight * image_relation + self.micro_weight * micro)
        return dict(loss=total, true=true, raad=raad, image_cosine=image_cosine,
                    image_relation=image_relation, micro=micro, image_ot=image_ot, ghi_ot=ghi_ot,
                    confidence_mean=confidence.sum() / kd_valid.sum().clamp_min(1),
                    confidence_low_fraction=((confidence < .1) & kd_valid).sum() / kd_valid.sum().clamp_min(1))
