"""Distil visual features at the same historical frame and image position.

DINOv2 patch tokens retain their raster-grid order after self-attention. Restore
that grid, resize the student's CNN map to the same coordinates, and compare
only corresponding locations. No token assignment or transport plan is used.
Larger local discrepancies receive more weight within each frame, independently
at the shallow, middle and deep visual stages.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .tri_distillation import TemporalFeatureCapture


SPATIAL_STAGES = ("early", "middle", "late")


class SpatialFeatureCapture(TemporalFeatureCapture):
    """Expose all frames' spatial features alongside existing temporal features.

    Teacher maps are DINOv2 blocks 3/7/11 outputs, before final token
    normalization. Student maps are MobileNet features 3/8/12 outputs, before
    global average pooling. Calling this wrapper leaves model predictions and
    state-dict keys unchanged; ``close()`` removes every hook.
    """

    def __init__(self, model, role, teacher_layers=(3, 7, 11), student_layers=(3, 8, 12)):
        if role not in {"teacher", "student"}:
            raise ValueError("role must be 'teacher' or 'student'")
        indices = teacher_layers if role == "teacher" else student_layers
        self.stages = SPATIAL_STAGES
        if role == "teacher" and len(teacher_layers) == 1:
            self.stages = ("late",)
        elif role == "student" and getattr(model, "image_fpn", None) is not None:
            self.stages = ("fused",)
        elif len(indices) != len(SPATIAL_STAGES):
            raise ValueError("spatial capture requires early, middle and late layer indices")
        encoder = model.image_encoder
        if role == "teacher":
            # timm's dynamic-image DINOv2 keeps its pretrained 518px grid in
            # patch_embed.grid_size, although this teacher resizes frames to
            # vision_input_size (224px). Restore the actual forward grid.
            if hasattr(model, "vision_input_size"):
                image_size = model.vision_input_size
                image_size = (image_size, image_size) if isinstance(image_size, int) else image_size
                patch_size = encoder.patch_embed.patch_size
                patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
                self.grid_size = tuple(size // patch for size, patch in zip(image_size, patch_size))
            else:
                self.grid_size = tuple(encoder.patch_embed.grid_size)
            self.prefix_tokens = int(getattr(encoder, "num_prefix_tokens", 1))
            modules = [encoder.blocks[index] for index in indices]
        elif self.stages == ("fused",):
            modules = [model.image_fpn]
        else:
            modules = [encoder[index] for index in indices]
        super().__init__(model, role)
        for stage, module in zip(self.stages, modules):
            self.handles.append(module.register_forward_hook(self._spatial_hook(stage)))

    def _spatial_hook(self, stage):
        def capture(module, inputs, output):
            self.values[f"image_spatial_{stage}"] = output.detach() if self.role == "teacher" else output
        return capture

    def __call__(self, images, history):
        if images.ndim != 5:
            raise ValueError("images must have shape [batch, history, channels, height, width]")
        batch, frames = images.shape[:2]
        prediction, features = super().__call__(images, history)
        spatial_layers = {}
        for stage in self.stages:
            spatial = features.pop(f"image_spatial_{stage}")
            if self.role == "teacher":
                height, width = self.grid_size
                if spatial.ndim != 3 or spatial.shape[:2] != (
                    batch * frames, self.prefix_tokens + height * width
                ):
                    raise ValueError("teacher block tokens do not match the patch grid and history")
                spatial = spatial[:, self.prefix_tokens:].transpose(1, 2).reshape(
                    batch * frames, spatial.shape[-1], height, width
                )
            elif spatial.ndim != 4 or spatial.shape[0] != batch * frames:
                raise ValueError("student features must preserve the flattened batch/history axis")
            spatial_layers[stage] = spatial.reshape(batch, frames, *spatial.shape[1:])
        if len(self.stages) > 1:
            features["image_spatial_layers"] = spatial_layers
        features["image_spatial"] = spatial_layers[self.stages[-1]]
        return prediction, features


class PointwiseSpatialLoss(nn.Module):
    """Distance-weighted cosine loss at identical frame/grid indices.

    Inputs are ``[B, T, C, H, W]``. A shared 1x1 convolution only changes the
    student's channel dimension; bilinear interpolation fixes the spatial grid
    to the teacher's. Neither operation chooses correspondences from content.
    Spatial weights are softmax(distance.detach()/temperature), normalized
    independently for each sample and frame. Distant locations get more weight.
    """

    def __init__(self, student_channels=576, teacher_channels=384, temperature=.1):
        super().__init__()
        if temperature <= 0:
            raise ValueError("spatial weighting temperature must be positive")
        self.temperature = temperature
        self.projector = nn.Conv2d(student_channels, teacher_channels, kernel_size=1, bias=False)

    def forward(self, student_spatial, teacher_spatial, return_weights=False):
        if student_spatial.ndim != 5 or teacher_spatial.ndim != 5:
            raise ValueError("spatial features must have shape [B,T,C,H,W]")
        if student_spatial.shape[:2] != teacher_spatial.shape[:2]:
            raise ValueError("teacher and student must have the same batch and historical frames")
        if student_spatial.shape[2] != self.projector.in_channels:
            raise ValueError("student spatial channels disagree with the channel projector")
        if teacher_spatial.shape[2] != self.projector.out_channels:
            raise ValueError("teacher spatial channels disagree with the channel projector")
        batch, frames = student_spatial.shape[:2]
        with torch.autocast(student_spatial.device.type, enabled=False):
            student = self.projector(student_spatial.float().reshape(
                batch * frames, *student_spatial.shape[2:]
            ))
            teacher = teacher_spatial.detach().float().reshape(
                batch * frames, *teacher_spatial.shape[2:]
            )
            if student.shape[-2:] != teacher.shape[-2:]:
                student = F.interpolate(student, size=teacher.shape[-2:], mode="bilinear", align_corners=False)
            student = F.normalize(student, dim=1)
            teacher = F.normalize(teacher, dim=1)
            distance = (1 - (student * teacher).sum(dim=1)).clamp_min(0)
            weights = F.softmax(distance.detach().flatten(1) / self.temperature, dim=1).reshape_as(distance)
            value = (weights * distance).sum(dim=(-2, -1)).mean()
        if return_weights:
            return value, weights.reshape(batch, frames, *weights.shape[-2:])
        return value


class MultiScaleSpatialLoss(nn.Module):
    """Average independently normalized shallow/middle/deep spatial losses.

    Each stage owns its channel projector and normalizes its spatial weights
    before stage averaging, so feature-map resolution does not change its total
    contribution. All historical frames retain their original ordering.
    """

    def __init__(self, student_channels=(24, 48, 576), teacher_channels=(384, 384, 384),
                 temperature=.1, stage_weights=(1., 1., 1.)):
        super().__init__()
        if any(len(values) != len(SPATIAL_STAGES) for values in (
            student_channels, teacher_channels, stage_weights
        )):
            raise ValueError("spatial channels and weights must describe early, middle and late stages")
        if any(weight < 0 for weight in stage_weights) or sum(stage_weights) <= 0:
            raise ValueError("spatial stage weights must be nonnegative with a positive sum")
        self.stage_weights = tuple(stage_weights)
        self.layers = nn.ModuleDict({
            stage: PointwiseSpatialLoss(student, teacher, temperature)
            for stage, student, teacher in zip(SPATIAL_STAGES, student_channels, teacher_channels)
        })

    def forward(self, student_layers, teacher_layers, return_details=False):
        values = {
            stage: self.layers[stage](student_layers[stage], teacher_layers[stage])
            for stage in SPATIAL_STAGES
        }
        total = sum(weight * values[stage] for stage, weight in zip(SPATIAL_STAGES, self.stage_weights)) / sum(self.stage_weights)
        return (total, values) if return_details else total
