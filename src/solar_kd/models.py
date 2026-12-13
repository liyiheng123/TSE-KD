"""Teacher/student models for two-modal solar irradiance forecasting.

Both models consume a sequence of sky images and the aligned historical
irradiance sequence.  The teacher uses three supervised experts, while the
student keeps one compact gated-fusion prediction head based on
MobileNetV3-Small.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    mobilenet_v3_large,
    mobilenet_v3_small,
)


FeatureDict = Dict[str, torch.Tensor]


class IrradianceTemporalEncoder(nn.Module):
    """Encode the complete irradiance history and its recent trend."""

    def __init__(
        self,
        irradiance_dim: int = 64,
        output_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.value_encoder = nn.Sequential(
            nn.Linear(1, irradiance_dim),
            nn.SiLU(),
            nn.LayerNorm(irradiance_dim),
        )
        self.temporal_lstm = nn.LSTM(
            input_size=irradiance_dim,
            hidden_size=output_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Mean and variability of first-order changes explicitly describe
        # ramp direction and strength without fixing the input sequence length.
        self.trend_encoder = nn.Sequential(
            nn.Linear(2, output_dim),
            nn.SiLU(),
            nn.Linear(output_dim, output_dim),
        )
        self.output_projection = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.SiLU(),
            nn.LayerNorm(output_dim),
            nn.Dropout(dropout),
        )

    def forward(self, irradiance: torch.Tensor) -> torch.Tensor:
        if irradiance.ndim == 3 and irradiance.size(-1) == 1:
            irradiance = irradiance.squeeze(-1)
        if irradiance.ndim != 2:
            raise ValueError(
                "irradiance must have shape [batch, history] or "
                f"[batch, history, 1], got {tuple(irradiance.shape)}"
            )

        sequence = self.value_encoder(irradiance.unsqueeze(-1))
        _, (hidden, _) = self.temporal_lstm(sequence)
        temporal_feature = hidden[-1]

        if irradiance.size(1) > 1:
            difference = irradiance[:, 1:] - irradiance[:, :-1]
            # unbiased=False avoids NaN when only one difference is present.
            trend_statistics = torch.stack(
                [difference.mean(dim=1), difference.std(dim=1, unbiased=False)],
                dim=1,
            )
        else:
            trend_statistics = irradiance.new_zeros(irradiance.size(0), 2)
        trend_feature = self.trend_encoder(trend_statistics)
        return self.output_projection(
            torch.cat([temporal_feature, trend_feature], dim=1)
        )


class GatedMultimodalFusion(nn.Module):
    """Learn a sample-dependent balance between image and time-series cues."""

    def __init__(self, feature_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.image_projection = nn.Linear(feature_dim, feature_dim)
        self.temporal_projection = nn.Linear(feature_dim, feature_dim)
        self.gate = nn.Sequential(
            nn.Linear(feature_dim * 3, feature_dim),
            nn.SiLU(),
            nn.Linear(feature_dim, feature_dim),
            nn.Sigmoid(),
        )
        self.output = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.SiLU(),
            nn.LayerNorm(feature_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self, image_feature: torch.Tensor, temporal_feature: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        image_feature = self.image_projection(image_feature)
        temporal_feature = self.temporal_projection(temporal_feature)
        gate = self.gate(
            torch.cat(
                [
                    image_feature,
                    temporal_feature,
                    torch.abs(image_feature - temporal_feature),
                ],
                dim=1,
            )
        )
        fused = gate * image_feature + (1.0 - gate) * temporal_feature
        return self.output(fused), gate


def _prediction_head(
    feature_dim: int,
    num_outputs: int,
    dropout: float,
    *,
    zero_init_output: bool = False,
    input_dim: int | None = None,
) -> nn.Sequential:
    head = nn.Sequential(
        nn.Linear(feature_dim if input_dim is None else input_dim, feature_dim),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(feature_dim, num_outputs),
    )
    if zero_init_output:
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
    return head


DINOV2_VITS14_MODEL = "vit_small_patch14_dinov2.lvd142m"


def _load_dinov2_backbone(
    model_name: str,
    pretrained_backbone: bool,
    pretrained_path: Optional[str],
) -> nn.Module:
    """Build DINOv2 ViT-S/14 and optionally load the official local weights."""

    if model_name != DINOV2_VITS14_MODEL:
        raise ValueError(
            f"unsupported teacher vision backbone: {model_name}; "
            f"expected {DINOV2_VITS14_MODEL}"
        )
    backbone = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=0,
        dynamic_img_size=True,
    )
    if not pretrained_backbone:
        return backbone
    if not pretrained_path:
        raise ValueError("pretrained_path is required for the DINOv2 teacher")

    path = Path(pretrained_path).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    if not path.is_file():
        raise FileNotFoundError(f"DINOv2 pretrained weights not found: {path}")

    try:
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(state_dict, dict):
            raise TypeError("checkpoint must contain a state-dict mapping")
        # The official training checkpoint includes a mask token. timm's
        # inference-only DINOv2 backbone intentionally omits it; all remaining
        # parameters must match exactly.
        state_dict = dict(state_dict)
        state_dict.pop("mask_token", None)
        backbone.load_state_dict(state_dict, strict=True)
    except (RuntimeError, OSError, TypeError) as error:
        raise RuntimeError(
            f"failed to load DINOv2 weights from {path}: {error}"
        ) from error
    print(f"Loaded teacher DINOv2 ViT-S/14 backbone: {path}", flush=True)
    return backbone


class MultiExpertTeacher(nn.Module):
    """High-capacity teacher with image, temporal and fusion experts.

    A learned gate assigns a separate mixture weight to every sample, forecast
    horizon and expert.  The auxiliary expert predictions are exposed so they
    can be supervised during teacher training and used to estimate teacher
    confidence during distillation.
    """

    def __init__(
        self,
        stack: int = 3,
        irradiance_dim: int = 64,
        fusion_dim: int = 128,
        image_lstm_layers: int = 2,
        temporal_lstm_layers: int = 1,
        num_outputs: int = 3,
        dropout: float = 0.2,
        pretrained_backbone: bool = True,
        pretrained_path: Optional[str] = "weights/pretrained/dinov2_vits14_pretrain.pth",
        vision_backbone: str = DINOV2_VITS14_MODEL,
        vision_input_size: int = 224,
        freeze_backbone: bool = True,
        imagenet_normalize: bool = True,
        normalize_irradiance: bool = False,
        irradiance_mean: float = 0.0,
        irradiance_std: float = 1.0,
        residual_prediction: bool = False,
        validate_history_length: bool = False,
    ) -> None:
        super().__init__()
        if stack <= 0:
            raise ValueError("stack must be positive")
        if vision_input_size <= 0 or vision_input_size % 14 != 0:
            raise ValueError("vision_input_size must be a positive multiple of 14")
        if normalize_irradiance and irradiance_std <= 0.0:
            raise ValueError("irradiance_std must be positive")
        self.stack = stack
        self.num_outputs = num_outputs
        self.vision_input_size = int(vision_input_size)
        self.freeze_backbone = bool(freeze_backbone)
        self.imagenet_normalize = imagenet_normalize
        self.normalize_irradiance = normalize_irradiance
        self.irradiance_mean = float(irradiance_mean)
        self.irradiance_std = float(irradiance_std)
        self.residual_prediction = residual_prediction
        self.validate_history_length = validate_history_length
        # DINOv2 uses the standard ImageNet normalization statistics.
        self.register_buffer(
            "_image_mean",
            torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(
                1, 3, 1, 1
            ),
            persistent=False,
        )
        self.register_buffer(
            "_image_std",
            torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(
                1, 3, 1, 1
            ),
            persistent=False,
        )

        self.image_encoder = _load_dinov2_backbone(
            vision_backbone,
            pretrained_backbone,
            pretrained_path,
        )
        if self.freeze_backbone:
            self.image_encoder.requires_grad_(False)
            self.image_encoder.eval()
        self.image_lstm = nn.LSTM(
            input_size=int(self.image_encoder.num_features),
            hidden_size=fusion_dim,
            num_layers=image_lstm_layers,
            batch_first=True,
            dropout=dropout if image_lstm_layers > 1 else 0.0,
        )
        self.image_norm = nn.LayerNorm(fusion_dim)
        self.temporal_encoder = IrradianceTemporalEncoder(
            irradiance_dim=irradiance_dim,
            output_dim=fusion_dim,
            num_layers=temporal_lstm_layers,
            dropout=dropout,
        )
        self.fusion = GatedMultimodalFusion(fusion_dim, dropout)

        self.image_expert = _prediction_head(
            fusion_dim,
            num_outputs,
            dropout,
            zero_init_output=residual_prediction,
        )
        self.temporal_expert = _prediction_head(
            fusion_dim,
            num_outputs,
            dropout,
            zero_init_output=residual_prediction,
        )
        self.fusion_expert = _prediction_head(
            fusion_dim,
            num_outputs,
            dropout,
            zero_init_output=residual_prediction,
        )
        self.expert_gate = nn.Sequential(
            nn.Linear(fusion_dim * 3, fusion_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, num_outputs * 3),
        )

    def train(self, mode: bool = True) -> "MultiExpertTeacher":
        super().train(mode)
        # A frozen DINOv2 encoder must stay deterministic even while the
        # forecasting heads are in training mode.
        if self.freeze_backbone:
            self.image_encoder.eval()
        return self

    def _encode_images(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 5:
            raise ValueError(
                f"images must have shape [batch, history, C, H, W], got {tuple(images.shape)}"
            )
        batch_size, history, channels, height, width = images.shape
        if self.validate_history_length and history != self.stack:
            raise ValueError(f"expected {self.stack} image frames, got {history}")
        if channels != 3:
            raise ValueError("DINOv2 requires three-channel RGB images")
        frames = images.reshape(batch_size * history, channels, height, width)
        if (height, width) != (self.vision_input_size, self.vision_input_size):
            frames = F.interpolate(
                frames,
                size=(self.vision_input_size, self.vision_input_size),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
        if self.imagenet_normalize:
            frames = (frames - self._image_mean) / self._image_std
        if self.freeze_backbone:
            with torch.no_grad():
                frame_features = self.image_encoder(frames)
        else:
            frame_features = self.image_encoder(frames)
        frame_features = frame_features.reshape(batch_size, history, -1)
        _, (hidden, _) = self.image_lstm(frame_features)
        return self.image_norm(hidden[-1])

    def forward(
        self, images: torch.Tensor, irradiance: torch.Tensor
    ) -> Tuple[torch.Tensor, FeatureDict]:
        image_feature = self._encode_images(images)
        if irradiance.ndim == 3 and irradiance.size(-1) == 1:
            irradiance_values = irradiance.squeeze(-1)
        else:
            irradiance_values = irradiance
        if irradiance_values.ndim != 2:
            raise ValueError(
                "irradiance must have shape [batch, history] or "
                f"[batch, history, 1], got {tuple(irradiance.shape)}"
            )
        if self.validate_history_length and irradiance_values.size(1) != self.stack:
            raise ValueError(
                f"expected {self.stack} irradiance values, "
                f"got {irradiance_values.size(1)}"
            )
        temporal_input = irradiance_values
        if self.normalize_irradiance:
            temporal_input = (
                temporal_input - self.irradiance_mean
            ) / self.irradiance_std
        temporal_feature = self.temporal_encoder(temporal_input)
        fusion_feature, fusion_gate = self.fusion(image_feature, temporal_feature)

        expert_predictions = torch.stack(
            [
                self.image_expert(image_feature),
                self.temporal_expert(temporal_feature),
                self.fusion_expert(fusion_feature),
            ],
            dim=-1,
        )
        if self.residual_prediction:
            persistence = irradiance_values[:, -1].view(-1, 1, 1)
            expert_predictions = expert_predictions + persistence
        gate_input = torch.cat(
            [
                image_feature,
                temporal_feature,
                torch.abs(image_feature - temporal_feature),
            ],
            dim=1,
        )
        expert_weights = torch.softmax(
            self.expert_gate(gate_input).view(-1, self.num_outputs, 3), dim=-1
        )
        prediction = (expert_predictions * expert_weights).sum(dim=-1)

        features = {
            "image": image_feature,
            "temporal": temporal_feature,
            "fusion": fusion_feature,
            "fusion_gate": fusion_gate,
            "expert_predictions": expert_predictions,
            "expert_weights": expert_weights,
        }
        return prediction, features


class TenMinuteTeacher(MultiExpertTeacher):
    """Dedicated single-output teacher for the 10-minute irradiance target."""

    def __init__(self, **kwargs) -> None:
        if kwargs.pop("num_outputs", 1) != 1:
            raise ValueError("TenMinuteTeacher requires num_outputs=1")
        super().__init__(num_outputs=1, **kwargs)


class MobileNetV3GatedStudent(nn.Module):
    """Compact MobileNetV3 student with gated or direct concatenation fusion.

    Gated fusion remains the default for historical checkpoint compatibility.
    Concatenation joins the two encoded vectors directly before the predictor.
    """

    def __init__(
        self,
        stack: int = 3,
        irradiance_dim: int = 48,
        fusion_dim: int = 128,
        image_lstm_layers: int = 1,
        temporal_lstm_layers: int = 1,
        num_outputs: int = 3,
        dropout: float = 0.2,
        pretrained_backbone: bool = False,
        vision_backbone: str = "mobilenet_v3_small",
        imagenet_normalize: bool = False,
        normalize_irradiance: bool = False,
        irradiance_mean: float = 0.0,
        irradiance_std: float = 1.0,
        residual_prediction: bool = False,
        validate_history_length: bool = False,
        fusion_type: str = "gated",
    ) -> None:
        super().__init__()
        if fusion_type not in ("gated", "concat"):
            raise ValueError("student fusion_type must be gated or concat")
        self.fusion_type = fusion_type
        self.stack = stack
        self.imagenet_normalize = bool(imagenet_normalize)
        self.normalize_irradiance = bool(normalize_irradiance)
        self.irradiance_mean = float(irradiance_mean)
        self.irradiance_std = float(irradiance_std)
        self.residual_prediction = bool(residual_prediction)
        self.validate_history_length = bool(validate_history_length)
        if self.normalize_irradiance and self.irradiance_std <= 0.0:
            raise ValueError("irradiance_std must be positive")
        self.register_buffer(
            "_image_mean",
            torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(
                1, 3, 1, 1
            ),
            persistent=False,
        )
        self.register_buffer(
            "_image_std",
            torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(
                1, 3, 1, 1
            ),
            persistent=False,
        )

        if vision_backbone == "mobilenet_v3_small":
            constructor = mobilenet_v3_small
            weights = (
                MobileNet_V3_Small_Weights.DEFAULT if pretrained_backbone else None
            )
        elif vision_backbone == "mobilenet_v3_large":
            constructor = mobilenet_v3_large
            weights = (
                MobileNet_V3_Large_Weights.DEFAULT if pretrained_backbone else None
            )
        else:
            raise ValueError(f"unsupported student vision backbone: {vision_backbone}")
        try:
            mobilenet = constructor(weights=weights)
        except (RuntimeError, OSError) as error:
            print(
                "Warning: MobileNetV3 pretrained weights unavailable "
                f"({error}); using random initialization"
            )
            mobilenet = constructor(weights=None)
        self.image_encoder = mobilenet.features
        self.image_pool = nn.AdaptiveAvgPool2d(1)
        self.image_lstm = nn.LSTM(
            input_size=int(mobilenet.classifier[0].in_features),
            hidden_size=fusion_dim,
            num_layers=image_lstm_layers,
            batch_first=True,
            dropout=dropout if image_lstm_layers > 1 else 0.0,
        )
        self.image_norm = nn.LayerNorm(fusion_dim)
        self.concat_norm = nn.Identity()
        self.fusion_projection = nn.Identity()
        self.temporal_encoder = IrradianceTemporalEncoder(
            irradiance_dim=irradiance_dim,
            output_dim=fusion_dim,
            num_layers=temporal_lstm_layers,
            dropout=dropout,
        )
        self.fusion = (
            GatedMultimodalFusion(fusion_dim, dropout) if fusion_type == "gated" else None
        )
        self.predictor = _prediction_head(
            fusion_dim,
            num_outputs,
            dropout,
            zero_init_output=self.residual_prediction,
            input_dim=fusion_dim * 2 if fusion_type == "concat" else fusion_dim,
        )

    def _encode_images(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 5:
            raise ValueError(
                f"images must have shape [batch, history, C, H, W], got {tuple(images.shape)}"
            )
        batch_size, history, channels, height, width = images.shape
        if self.validate_history_length and history != self.stack:
            raise ValueError(f"expected {self.stack} image frames, got {history}")
        if channels != 3:
            raise ValueError("MobileNetV3 requires three-channel RGB images")
        frames = images.reshape(batch_size * history, channels, height, width)
        if self.imagenet_normalize:
            frames = (frames - self._image_mean) / self._image_std
        frame_features = self.image_encoder(frames)
        frame_features = self.image_pool(frame_features).flatten(1)
        frame_features = frame_features.reshape(batch_size, history, -1)
        _, (hidden, _) = self.image_lstm(frame_features)
        return self.image_norm(hidden[-1])

    def forward(
        self, images: torch.Tensor, irradiance: torch.Tensor
    ) -> Tuple[torch.Tensor, FeatureDict]:
        image_feature = self._encode_images(images)
        if irradiance.ndim == 3 and irradiance.size(-1) == 1:
            irradiance_values = irradiance.squeeze(-1)
        else:
            irradiance_values = irradiance
        if irradiance_values.ndim != 2:
            raise ValueError(
                "irradiance must have shape [batch, history] or "
                f"[batch, history, 1], got {tuple(irradiance.shape)}"
            )
        if self.validate_history_length and irradiance_values.size(1) != self.stack:
            raise ValueError(
                f"expected {self.stack} irradiance values, "
                f"got {irradiance_values.size(1)}"
            )
        temporal_input = irradiance_values
        if self.normalize_irradiance:
            temporal_input = (
                temporal_input - self.irradiance_mean
            ) / self.irradiance_std
        temporal_feature = self.temporal_encoder(temporal_input)
        if self.fusion_type == "concat":
            concat_feature = torch.cat((self.concat_norm(image_feature),
                                        self.concat_norm(temporal_feature)), dim=-1)
            fusion_feature = self.fusion_projection(concat_feature)
        else:
            fusion_feature, fusion_gate = self.fusion(image_feature, temporal_feature)
        prediction = self.predictor(fusion_feature)
        if self.residual_prediction:
            prediction = prediction + irradiance_values[:, -1:].expand_as(prediction)
        features = {
            "image": image_feature,
            "temporal": temporal_feature,
            "fusion": fusion_feature,
        }
        if self.fusion_type == "gated":
            features["fusion_gate"] = fusion_gate
        else:
            features["concat"] = concat_feature
        return prediction, features
