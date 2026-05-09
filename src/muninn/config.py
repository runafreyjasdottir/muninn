"""
Muninn Configuration
=====================
Hebbian learning parameters named after Norse concepts.
"""

from dataclasses import dataclass, field
from typing import Optional
import os


@dataclass
class MuninnConfig:
    """Configuration for Muninn Hebbian learning system.
    
    Named for Odin's memory-raven who ensures nothing is truly forgotten,
    only waiting to be recalled when the time is right.
    """
    # ─── Database ──────────────────────────────────────────────────────────
    db_path: str = os.path.expanduser("~/.hermes/memory/muninn_hebbian.db")
    
    # ─── Hebbian Learning Parameters ──────────────────────────────────────
    # LTP (Long-Term Potentiation): When memories fire together
    ltp_rate: float = 0.1           # Strength increase per co-activation
    ltp_window_seconds: float = 300  # 5-minute co-activation window
    
    # LTD (Long-Term Depression): When connections aren't used
    ltd_rate: float = 0.01          # Strength decrease per decay cycle
    decay_halflife_days: float = 30  # Ebbinghaus forgetting curve halflife
    
    # ─── Consolidation ────────────────────────────────────────────────────
    consolidation_threshold: float = 0.8    # Strength threshold for promotion
    consolidation_boost: float = 0.3       # Boost when consolidating
    
    # ─── Pruning ─────────────────────────────────────────────────────────
    pruning_threshold: float = 0.05        # Below this, connection dies
    max_connections_per_node: int = 50     # Max connections per memory
    pruning_interval_hours: float = 24     # How often to prune
    
    # ─── Reinforcement ───────────────────────────────────────────────────
    access_reinforcement: float = 0.05    # Strength boost on access
    emotional_weight: float = 0.2         # Emotional valence multiplier
    
    # ─── Association ─────────────────────────────────────────────────────
    min_association_strength: float = 0.1  # Min strength for association query
    max_association_depth: int = 3         # Max hops for transitive associations


# ─── Singleton Config ──────────────────────────────────────────────────────
_config: Optional[MuninnConfig] = None


def get_config() -> MuninnConfig:
    """Get or create the global Muninn configuration."""
    global _config
    if _config is None:
        _config = MuninnConfig()
    return _config


def set_config(config: MuninnConfig):
    """Override the global configuration."""
    global _config
    _config = config