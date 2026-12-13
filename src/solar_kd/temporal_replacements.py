"""Single-H60 image/GHI forecasting with Transformer or pinned DSD LMPNet."""
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .models import MultiExpertTeacher, MobileNetV3GatedStudent, _prediction_head
from .vendor.dsd_lmpnet import Model as DSDLMPNet


class SmallTemporalTransformer(nn.Module):
    def __init__(self, input_dim, history=4, output_dim=128, d_model=128,
                 layers=2, heads=4, feedforward=256, dropout=.1):
        super().__init__()
        self.input_dim, self.history = input_dim, history
        self.input_projection = nn.Linear(input_dim, d_model)
        self.position = nn.Parameter(torch.empty(1, history, d_model))
        nn.init.normal_(self.position, std=.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, feedforward, dropout,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d_model),
                                            enable_nested_tensor=False)
        # TransformerEncoder initially deep-copies layers; initialize each
        # attention/feedforward matrix independently before any task training.
        for module in self.encoder.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.MultiheadAttention):
                nn.init.xavier_uniform_(module.in_proj_weight)
                if module.in_proj_bias is not None:
                    nn.init.zeros_(module.in_proj_bias)
        self.output = nn.Linear(d_model, output_dim) if d_model != output_dim else nn.Identity()

    def forward(self, sequence):
        if sequence.ndim == 2:
            sequence = sequence.unsqueeze(-1)
        if sequence.shape[1:] != (self.history, self.input_dim):
            raise ValueError(f'expected [B,{self.history},{self.input_dim}], got {tuple(sequence.shape)}')
        tokens = self.input_projection(sequence) + self.position
        # Every token is historical. Full historical attention uses no future labels.
        return self.output(self.encoder(tokens)[:, -1])


class LMPTemporalEncoder(nn.Module):
    """Run the original complete LMPNet, then expose a compact fusion vector.

    The one-step prediction carries trend/level; pooled latent features carry
    the nonlinear residual representation. Both original LMPNet branches and
    its compressor participate in the final GHI regression gradient.
    """
    def __init__(self, input_dim, history=4, output_dim=128, d_model=128,
                 layers=1, moving_avg=3, dropout=.1):
        super().__init__()
        if history < 2 or moving_avg < 1 or moving_avg % 2 != 1:
            raise ValueError('LMPNet needs history>=2 and a positive odd moving-average window')
        self.input_dim, self.history = input_dim, history
        settings = SimpleNamespace(seq_len=history, pred_len=1, enc_in=input_dim,
                                   d_model=d_model, e_layers=layers, moving_avg=moving_avg,
                                   dropout=dropout, rev_in=1)
        self.lmpnet = DSDLMPNet(settings)
        self.output = nn.Sequential(nn.Linear(input_dim + d_model, output_dim),
                                    nn.SiLU(), nn.LayerNorm(output_dim))

    def forward(self, sequence):
        if sequence.ndim == 2:
            sequence = sequence.unsqueeze(-1)
        if sequence.shape[1:] != (self.history, self.input_dim):
            raise ValueError(f'expected [B,{self.history},{self.input_dim}], got {tuple(sequence.shape)}')
        one_step, latent = self.lmpnet(sequence, None, None, None, return_feature=True)
        return self.output(torch.cat([one_step[:, 0], latent.mean(dim=1)], dim=-1))


class _ImageSequence:
    def _image_sequence(self, images, teacher):
        if images.ndim != 5 or images.shape[1] != self.stack or images.shape[2] != 3:
            raise ValueError(f'expected [B,{self.stack},3,H,W], got {tuple(images.shape)}')
        batch, history, channels, height, width = images.shape
        frames = images.reshape(batch * history, channels, height, width)
        if teacher and (height, width) != (self.vision_input_size, self.vision_input_size):
            frames = F.interpolate(frames, size=(self.vision_input_size, self.vision_input_size),
                                   mode='bicubic', align_corners=False, antialias=True)
        if self.imagenet_normalize:
            frames = (frames - self._image_mean) / self._image_std
        if teacher and self.freeze_backbone:
            with torch.no_grad():
                features = self.image_encoder(frames)
        elif teacher:
            features = self.image_encoder(frames)
        else:
            features = self.image_pool(self._student_frame_map(frames)).flatten(1)
        return features.reshape(batch, history, -1)


class H60TransformerTeacher(_ImageSequence, MultiExpertTeacher):
    def __init__(self, transformer=None, replace_image_temporal=True, **settings):
        if settings.get('num_outputs', 1) != 1:
            raise ValueError('this experiment has exactly one H60 output')
        settings['num_outputs'] = 1
        super().__init__(**settings)
        dimension = self.fusion_expert[0].in_features
        spec = dict(transformer or {})
        self.temporal_encoder = SmallTemporalTransformer(1, self.stack, dimension, **spec)
        if replace_image_temporal:
            self.image_temporal = SmallTemporalTransformer(int(self.image_encoder.num_features),
                                                           self.stack, dimension, **spec)
            del self.image_lstm
        # Exactly one forecast head, with no auxiliary expert predictions/gate.
        self.predictor = self.fusion_expert
        for name in ('image_expert', 'temporal_expert', 'fusion_expert', 'expert_gate'):
            delattr(self, name)

    def _encode_images(self, images):
        if not hasattr(self, 'image_temporal'):
            return super()._encode_images(images)
        return self.image_norm(self.image_temporal(self._image_sequence(images, teacher=True)))

    def forward(self, images, irradiance):
        if irradiance.ndim == 3 and irradiance.size(-1) == 1:
            irradiance = irradiance.squeeze(-1)
        if irradiance.ndim != 2 or irradiance.shape[1] != self.stack:
            raise ValueError(f'expected irradiance [B,{self.stack}]')
        image = self._encode_images(images)
        values = (irradiance - self.irradiance_mean) / self.irradiance_std if self.normalize_irradiance else irradiance
        temporal = self.temporal_encoder(values)
        fusion, gate = self.fusion(image, temporal)
        prediction = self.predictor(fusion)
        if self.residual_prediction:
            prediction = prediction + irradiance[:, -1:]
        return prediction, {'image': image, 'temporal': temporal, 'fusion': fusion, 'fusion_gate': gate}


class ResizeConcatFPN(nn.Module):
    """Fuse the three MobileNetV3-Small stages on the first selected grid."""

    stages = (3, 8, 12)

    def __init__(self, out_channels):
        super().__init__()
        self.fuse = nn.Conv2d(24 + 48 + 576, out_channels, kernel_size=1)

    def forward(self, early, middle, late):
        size = early.shape[-2:]
        middle = F.interpolate(middle, size=size, mode='bilinear', align_corners=False)
        late = F.interpolate(late, size=size, mode='bilinear', align_corners=False)
        return self.fuse(torch.cat((early, middle, late), dim=1))


class SymmetricRangeNorm(nn.Module):
    """Map each sample's feature vector to [-1, 1]. A constant maps to zero."""

    def forward(self, vector):
        x = vector.float()
        low = x.amin(dim=-1, keepdim=True)
        span = x.amax(dim=-1, keepdim=True) - low
        varying = span > 0
        unit = (x - low) / torch.where(varying, span, 1.)
        return torch.where(varying, 2 * unit - 1, 0.).to(vector.dtype)


class H60LMPStudent(_ImageSequence, MobileNetV3GatedStudent):
    def __init__(self, lmpnet=None, replace_image_temporal=True, fpn_channels=None,
                 fpn_pool_size=1, freeze_teacher_decoder=False, teacher_decoder_dropout=.2,
                 **settings):
        if settings.get('num_outputs', 1) != 1:
            raise ValueError('this experiment has exactly one H60 output')
        settings['num_outputs'] = 1
        super().__init__(**settings)
        spec = dict(lmpnet or {})
        dimension = self.image_lstm.hidden_size
        image_dim = self.image_lstm.input_size
        self.freeze_teacher_decoder = freeze_teacher_decoder
        if freeze_teacher_decoder:
            if self.fusion_type != 'concat':
                raise ValueError('the frozen teacher decoder requires concatenated student branches')
            self.fusion_projection = nn.Linear(dimension * 2, dimension)
            self.predictor = _prediction_head(dimension, 1, teacher_decoder_dropout)
            self.predictor.requires_grad_(False).eval()
        self.image_fpn = None
        if not isinstance(fpn_pool_size, int) or fpn_pool_size < 1:
            raise ValueError('fpn_pool_size must be a positive integer')
        if fpn_pool_size != 1 and fpn_channels is None:
            raise ValueError('spatial grid pooling requires an FPN student')
        if fpn_channels is not None:
            if (not replace_image_temporal or self.fusion_type != 'concat'
                    or settings.get('vision_backbone', 'mobilenet_v3_small') != 'mobilenet_v3_small'):
                raise ValueError('the FPN student requires MobileNetV3-Small, image LMPNet and concat')
            self.image_fpn = ResizeConcatFPN(fpn_channels)
            self.concat_norm = SymmetricRangeNorm()
            image_dim = fpn_channels
            if fpn_pool_size > 1:
                # The ordered grid gives the readout separate weights for each region.
                self.image_pool = nn.Sequential(
                    nn.AdaptiveAvgPool2d((fpn_pool_size, fpn_pool_size)),
                    nn.Flatten(1),
                    nn.Linear(fpn_channels * fpn_pool_size ** 2, fpn_channels),
                )
        self.temporal_encoder = LMPTemporalEncoder(1, self.stack, dimension, **spec)
        if replace_image_temporal:
            self.image_temporal = LMPTemporalEncoder(image_dim, self.stack, dimension, **spec)
            del self.image_lstm

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_teacher_decoder:
            self.predictor.eval()
        return self

    def _student_frame_map(self, frames):
        if self.image_fpn is None:
            return self.image_encoder(frames)
        stages = []
        for index, block in enumerate(self.image_encoder):
            frames = block(frames)
            if index in self.image_fpn.stages:
                stages.append(frames)
        return self.image_fpn(*stages)

    def _encode_images(self, images):
        if not hasattr(self, 'image_temporal'):
            return super()._encode_images(images)
        return self.image_norm(self.image_temporal(self._image_sequence(images, teacher=False)))


def build_temporal_model(settings, role):
    settings = dict(settings)
    kind = settings.pop('model_type', None)
    if role == 'teacher' and kind == 'h60_temporal_transformer':
        return H60TransformerTeacher(**settings)
    if role == 'student' and kind == 'h60_lmpnet':
        return H60LMPStudent(**settings)
    raise ValueError(f'unsupported temporal replacement {role}/{kind}')
