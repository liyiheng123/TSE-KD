"""Clean teacher-student knowledge-distillation package for solar forecasting."""

from .losses import HomoscedasticUncertaintyWeighting, MultimodalRegressionKDLoss
from .models import MobileNetV3GatedStudent, MultiExpertTeacher

__all__ = [
    "MobileNetV3GatedStudent",
    "MultiExpertTeacher",
    "MultimodalRegressionKDLoss",
    "HomoscedasticUncertaintyWeighting",
]

__version__ = "0.2.0"
