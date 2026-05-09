"""
Muninn — Hebbian Learning Memory (HeLa-Mem)
==============================================

Named for Odin's memory-raven who strengthens the bonds
between memories that fire together.
"""

from .config import MuninnConfig, get_config, set_config
from .core import HebbianMemory

__all__ = [
    "HebbianMemory",
    "MuninnConfig",
    "get_config",
    "set_config",
]

__version__ = "1.0.0"