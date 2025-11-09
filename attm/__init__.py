"""
ATTM - 2D Atmospheric Tracer Transport Model

A fast implementation of 2D atmospheric tracer transport with advection,
diffusion, and deposition.
"""

from .core import integral_one_step, integral_multi_steps
from .grid import Grid2D
from .transport import AdvectionScheme, DiffusionScheme

__version__ = "0.1.0"
__all__ = [
    "integral_one_step",
    "integral_multi_steps",
    "Grid2D",
    "AdvectionScheme",
    "DiffusionScheme",
]
