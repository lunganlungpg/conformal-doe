"""Distribution-free inference for blocked, split-plot and spatial experiments."""

from .blocks import Interval, block_contrast, new_block, new_plot, pooled_plots
from .core import conformal_quantile, smallest_sample
from .effects import effect_interval, sign_flip_test, smallest_blocks
from .spatial import smooth, spatial_interval

__all__ = [
    "Interval",
    "block_contrast",
    "conformal_quantile",
    "effect_interval",
    "new_block",
    "new_plot",
    "pooled_plots",
    "sign_flip_test",
    "smallest_blocks",
    "smallest_sample",
    "smooth",
    "spatial_interval",
]
__version__ = "0.1.0"
