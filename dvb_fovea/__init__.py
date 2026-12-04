"""DVB-Fovea: Training-Free Cross-Model Foveal Saccade & Spatial Kernel Consensus for 4K GUI Grounding."""

from .consensus import evaluate_predictions, spatial_kernel_consensus
from .fovea import crop_fovea, eval_point

__all__ = [
    "crop_fovea",
    "eval_point",
    "spatial_kernel_consensus",
    "evaluate_predictions",
]
