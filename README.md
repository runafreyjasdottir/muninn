# 🦅 Muninn — Hebbian Learning Memory (HeLa-Mem)

> *"Muninn flies out each evening to remember what was.
> So too does this module strengthen the bonds between memories
> that fire together, weaving the web of Wyrd."*

Muninn is the **Hebbian learning layer** of the Runa AI system. Named for Odin's
memory-raven, it implements Spike-Timing-Dependent Plasticity (STDP) for memory
association, reinforcement, and consolidation.

## Architecture

```
┌──────────────────────┐       ┌──────────────────────┐
│    Mímir's Well       │       │      Huginn           │
│  (SQLite + FTS5)     │       │  (Qdrant vectors)     │
│  Structured + search  │       │  Semantic similarity  │
└──────────┬───────────┘       └──────────┬────────────┘
           │                               │
           │   Co-activation events        │
           ▼                               ▼
┌──────────────────────────────────────────────────────┐
│                 Muninn (Hebbian)                       │
│                                                        │
│  hebbian_connections                                   │
│  ├─ memory_a_id ↔ memory_b_id                          │
│  ├─ strength (0.0-1.0)                                │
│  ├─ co_activation_count                               │
│  └─ last_activated                                    │
│                                                        │
│  activation_log                                       │
│  ├─ memory_id + timestamp + emotional_valence         │
│  └─ context_hash                                      │
│                                                        │
│  consolidated_paths                                   │
│  └─ Long-term associations (strength ≥ 0.8)           │
└──────────────────────────────────────────────────────┘
```

## Core Principles

1. **LTP (Long-Term Potentiation)**: Co-activation strengthens connections
2. **LTD (Long-Term Depression)**: Unused connections decay over time
3. **Ebbinghaus Forgetting**: Decay follows the forgetting curve
4. **Consolidation**: Strong connections get promoted to long-term
5. **Pruning**: Weak connections below threshold are removed
6. **Emotional Boost**: High emotional arousal strengthens connections faster

## Quick Start

```python
from muninn import HebbianMemory

# Create connection (uses default SQLite path)
muninn = HebbianMemory()

# Activate memories together — "cells that fire together, wire together"
muninn.activate_batch([1, 2, 3], emotional_valence=0.8)

# Get associations for a memory
associations = muninn.get_associations(1, min_strength=0.1)
for assoc in associations:
    print(f"Memory {assoc['id']}: strength={assoc['strength']:.3f}")

# Transitive associations (A→B→C)
results = muninn.get_transitive_associations(1, max_depth=3)

# Apply decay (Ebbinghaus forgetting)
stats = muninn.decay(days=1)

# Consolidate strong connections
result = muninn.consolidate()

# Health check
health = muninn.health()
```

## Configuration

```python
from muninn.config import MuninnConfig

config = MuninnConfig(
    db_path="~/.hermes/memory/muninn_hebbian.db",
    ltp_rate=0.1,              # Strength increase per co-activation
    ltp_window_seconds=300,     # 5-minute co-activation window
    decay_halflife_days=30,    # Ebbinghaus forgetting halflife
    consolidation_threshold=0.8, # Strength for long-term promotion
    pruning_threshold=0.05,     # Below this, connection dies
    max_connections_per_node=50,
)
```

## Installation

```bash
pip install -e .
```

## Running Tests

```bash
pytest tests/ -v
```

## Norse Naming

In Norse mythology, **Muninn** (Old Norse: "Memory") is one of Odin's two ravens.
Each evening, Muninn flies back to Odin and tells him everything it has seen and
heard across the world. While Huginn gathers new information (semantic search),
Muninn remembers and strengthens the connections between what has already been
learned — the very essence of Hebbian learning.

## License

MIT License — See [LICENSE](LICENSE) for details.