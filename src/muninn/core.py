"""
Muninn Core — Hebbian Learning Memory
=======================================
Implements STDP-inspired Hebbian learning for memory association,
reinforcement, and consolidation.
"""

import json
import logging
import math
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .config import MuninnConfig, get_config

logger = logging.getLogger("muninn.core")


class HebbianMemory:
    """Muninn Hebbian Learning Memory System.
    
    Named for Odin's memory-raven who flies out each evening to remember
    what was. This system implements spike-timing-dependent plasticity
    for AI memory connections.
    
    When two memories are co-activated (retrieved together), their
    connection strength increases (LTP). When connections are unused,
    they decay (LTD). High-strength connections get consolidated into
    long-term memory; weak ones are pruned.
    
    Architecture:
        ┌──────────────────────────────────────┐
        │           Mímir's Well                │
        │     (memories, knowledge, entities)   │
        └───────────────┬──────────────────────┘
                        │
                        │ Co-activation events
                        ▼
        ┌──────────────────────────────────────┐
        │           Muninn (Hebbian)            │
        │                                       │
        │  hebbian_connections                  │
        │  ├─ memory_a_id → memory_b_id         │
        │  ├─ strength (0.0-1.0)               │
        │  ├─ co_activation_count               │
        │  └─ last_activated                    │
        │                                       │
        │  activation_log                       │
        │  ├─ memory_id                         │
        │  ├─ timestamp                         │
        │  └─ context_hash                      │
        │                                       │
        │  consolidated_paths                   │
        │  ├─ path_id                           │
        │  ├─ strength_threshold                │
        │  └─ created_at                        │
        └──────────────────────────────────────┘
    """

    def __init__(self, config: Optional[MuninnConfig] = None):
        self.config = config or get_config()
        self.db_path = Path(self.config.db_path)
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        """Get or create DB connection."""
        if self._conn is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
        return self._conn

    def _init_db(self):
        """Initialize Muninn's Hebbian database schema."""
        conn = self._get_conn()
        cursor = conn.cursor()
        
        # ─── Hebbian Connections ──────────────────────────────────────────
        # Bidirectional connections between memories
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS hebbian_connections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_a_id INTEGER NOT NULL,
                memory_b_id INTEGER NOT NULL,
                strength REAL NOT NULL DEFAULT 0.1,
                co_activation_count INTEGER NOT NULL DEFAULT 1,
                first_activated TEXT NOT NULL,
                last_activated TEXT NOT NULL,
                consolidated INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                UNIQUE(memory_a_id, memory_b_id),
                CHECK(strength >= 0.0 AND strength <= 1.0),
                CHECK(memory_a_id < memory_b_id)
            )
        """)
        
        # ─── Activation Log ──────────────────────────────────────────────
        # Records every time a memory is activated (retrieved)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS activation_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id INTEGER NOT NULL,
                activated_at TEXT NOT NULL DEFAULT (datetime('now')),
                context_hash TEXT,
                emotional_valence REAL DEFAULT 0.0,
                source TEXT DEFAULT 'retrieval'
            )
        """)
        
        # ─── Consolidated Paths ──────────────────────────────────────────
        # Memories that have been consolidated into long-term associations
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS consolidated_paths (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_ids TEXT NOT NULL,
                path_strength REAL NOT NULL,
                path_type TEXT NOT NULL DEFAULT 'hebbian',
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                last_reinforced TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)
        
        # ─── Indexes ──────────────────────────────────────────────────────
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_conn_a ON hebbian_connections(memory_a_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_conn_b ON hebbian_connections(memory_b_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_conn_strength ON hebbian_connections(strength)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_activation_time ON activation_log(activated_at)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_activation_memory ON activation_log(memory_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_path_type ON consolidated_paths(path_type)")
        
        conn.commit()
        logger.info("Muninn: Database initialized at %s", self.db_path)

    # ─── Core Hebbian Operations ──────────────────────────────────────────

    def activate(self, memory_id: int, emotional_valence: float = 0.0,
                 context_hash: str = "", source: str = "retrieval") -> None:
        """Record that a memory was activated (retrieved).
        
        This is the foundation of Hebbian learning — we log every activation
        so that co-activations within a time window create/strengthen connections.
        
        Args:
            memory_id: The ID of the activated memory
            emotional_valence: Emotional valence of the activation (-1.0 to 1.0)
            context_hash: Hash of the context (query/context around activation)
            source: What triggered this activation (retrieval, search, auto)
        """
        conn = self._get_conn()
        conn.execute(
            """INSERT INTO activation_log (memory_id, activated_at, context_hash, emotional_valence, source)
               VALUES (?, datetime('now'), ?, ?, ?)""",
            (memory_id, context_hash, emotional_valence, source),
        )
        conn.commit()

    def activate_batch(self, memory_ids: List[int], emotional_valence: float = 0.0,
                       context_hash: str = "", source: str = "retrieval") -> int:
        """Activate multiple memories simultaneously — the core of Hebbian learning.
        
        When memories are co-activated (retrieved together within the same context),
        their mutual connections are strengthened. This implements STDP:
        "Cells that fire together, wire together."
        
        Args:
            memory_ids: List of memory IDs that were co-activated
            emotional_valence: Emotional context of the activation
            context_hash: Hash of the retrieval context
            source: Source of the activation
            
        Returns:
            Number of connections created or strengthened
        """
        if len(memory_ids) < 2:
            # Single memory — just log activation
            for mid in memory_ids:
                self.activate(mid, emotional_valence, context_hash, source)
            return 0
        
        conn = self._get_conn()
        now = datetime.now().isoformat()
        connections_modified = 0
        
        # Log all activations
        for mid in memory_ids:
            conn.execute(
                """INSERT INTO activation_log (memory_id, activated_at, context_hash, emotional_valence, source)
                   VALUES (?, ?, ?, ?, ?)""",
                (mid, now, context_hash, emotional_valence, source),
            )
        
        # Strengthen connections between all co-activated pairs
        for i, id_a in enumerate(memory_ids):
            for id_b in memory_ids[i + 1:]:
                # Enforce id_a < id_b for unique constraint
                small, big = min(id_a, id_b), max(id_a, id_b)
                
                # Emotional boost: stronger emotions → stronger connections
                emotion_boost = 1.0 + (abs(emotional_valence) * self.config.emotional_weight)
                strength_increase = self.config.ltp_rate * emotion_boost
                
                # Try to update existing connection
                cursor = conn.execute(
                    """UPDATE hebbian_connections
                       SET strength = MIN(1.0, strength + ?),
                           co_activation_count = co_activation_count + 1,
                           last_activated = ?
                       WHERE memory_a_id = ? AND memory_b_id = ?""",
                    (strength_increase, now, small, big),
                )
                
                if cursor.rowcount == 0:
                    # Create new connection
                    conn.execute(
                        """INSERT INTO hebbian_connections
                           (memory_a_id, memory_b_id, strength, co_activation_count, first_activated, last_activated)
                           VALUES (?, ?, ?, 1, ?, ?)""",
                        (small, big, strength_increase, now, now),
                    )
                
                connections_modified += 1
        
        conn.commit()
        logger.debug("Muninn: Strengthened %d connections for %d co-activated memories",
                     connections_modified, len(memory_ids))
        return connections_modified

    def get_associations(self, memory_id: int, min_strength: Optional[float] = None,
                         limit: int = 20) -> List[Dict[str, Any]]:
        """Get all memories associated with a given memory via Hebbian connections.
        
        Args:
            memory_id: The seed memory ID
            min_strength: Minimum connection strength (default from config)
            limit: Maximum results
            
        Returns:
            List of dicts with id, strength, co_activation_count, etc.
        """
        min_strength = min_strength or self.config.min_association_strength
        conn = self._get_conn()
        
        cursor = conn.execute(
            """SELECT 
                   CASE WHEN memory_a_id = ? THEN memory_b_id ELSE memory_a_id END as associated_id,
                   strength, co_activation_count, last_activated, consolidated
               FROM hebbian_connections
               WHERE (memory_a_id = ? OR memory_b_id = ?)
                 AND strength >= ?
               ORDER BY strength DESC
               LIMIT ?""",
            (memory_id, memory_id, memory_id, min_strength, limit),
        )
        
        return [
            {
                "id": row["associated_id"],
                "strength": row["strength"],
                "co_activation_count": row["co_activation_count"],
                "last_activated": row["last_activated"],
                "consolidated": bool(row["consolidated"]),
            }
            for row in cursor.fetchall()
        ]

    def get_transitive_associations(self, memory_id: int, max_depth: Optional[int] = None,
                                    min_strength: Optional[float] = None) -> List[Dict[str, Any]]:
        """Find associations through transitive connections (A→B→C).
        
        Args:
            memory_id: Starting memory
            max_depth: Maximum hops (default from config)
            min_strength: Minimum connection strength
            
        Returns:
            List of transitive associations with path info
        """
        max_depth = max_depth or self.config.max_association_depth
        min_strength = min_strength or self.config.min_association_strength
        
        visited = {memory_id}
        current_level = [memory_id]
        all_associations = []
        
        for depth in range(1, max_depth + 1):
            next_level = []
            for mid in current_level:
                for assoc in self.get_associations(mid, min_strength=min_strength):
                    aid = assoc["id"]
                    if aid not in visited:
                        visited.add(aid)
                        assoc["depth"] = depth
                        assoc["path_via"] = mid
                        # Penalize transitive strength by depth
                        assoc["transitive_strength"] = assoc["strength"] / depth
                        all_associations.append(assoc)
                        next_level.append(aid)
            current_level = next_level
        
        # Sort by transitive strength
        all_associations.sort(key=lambda x: x["transitive_strength"], reverse=True)
        return all_associations

    # ─── Decay and Maintenance ────────────────────────────────────────────

    def decay(self, days: Optional[float] = None) -> Dict[str, int]:
        """Apply Ebbinghaus-like decay to all connections.
        
        Unused connections weaken over time following a forgetting curve.
        Connections that fall below the pruning threshold are removed.
        
        Args:
            days: Number of days to simulate decay for (default: 1 day)
            
        Returns:
            Dict with decay stats
        """
        days = days or 1.0
        conn = self._get_conn()
        
        # Ebbinghaus retention: R = e^(-t/S) where S = halflife/ln(2)
        halflife = self.config.decay_halflife_days
        decay_factor = math.exp(-days / (halflife / math.log(2)))
        # Convert to strength reduction
        strength_reduction = 1.0 - decay_factor
        
        # Decay all connections (Ebbinghaus forgetting curve)
        # Strength reduces proportionally to current strength
        cursor = conn.execute(
            """UPDATE hebbian_connections
               SET strength = MAX(0.0, strength * ?)""",
            (decay_factor,),
        )
        decayed = cursor.rowcount
        
        # Prune dead connections
        cursor = conn.execute(
            "DELETE FROM hebbian_connections WHERE strength < ?",
            (self.config.pruning_threshold,),
        )
        pruned = cursor.rowcount
        
        # Enforce max connections per node (two passes: memory_a_id, then memory_b_id)
        evicted = 0
        for col in ["memory_a_id", "memory_b_id"]:
            overconnected = conn.execute(
                f"""SELECT {col} as mid, COUNT(*) as cnt FROM hebbian_connections
                   GROUP BY {col} HAVING cnt > ?""",
                (self.config.max_connections_per_node,),
            ).fetchall()
            
            for row in overconnected:
                cursor = conn.execute(
                    f"""DELETE FROM hebbian_connections
                       WHERE {col} = ?
                       ORDER BY strength ASC
                       LIMIT ?""",
                    (row[0], row[1] - self.config.max_connections_per_node),
                )
                evicted += cursor.rowcount
        
        conn.commit()
        
        stats = {"decayed": decayed, "pruned": pruned, "evicted": evicted}
        logger.info("Muninn: Decay complete — %s", stats)
        return stats

    def consolidate(self, min_strength: Optional[float] = None) -> Dict[str, int]:
        """Consolidate high-strength connections into long-term paths.
        
        Connections above the consolidation threshold get promoted:
        - Marked as consolidated
        - Strength boosted
        - Added to consolidated_paths table
        
        Args:
            min_strength: Minimum strength for consolidation (default from config)
            
        Returns:
            Dict with consolidation stats
        """
        min_strength = min_strength or self.config.consolidation_threshold
        conn = self._get_conn()
        
        # Find connections ready for consolidation
        cursor = conn.execute(
            """SELECT id, memory_a_id, memory_b_id, strength, co_activation_count
               FROM hebbian_connections
               WHERE strength >= ? AND consolidated = 0""",
            (min_strength,),
        )
        
        consolidated_count = 0
        for row in cursor.fetchall():
            # Boost strength
            new_strength = min(1.0, row["strength"] + self.config.consolidation_boost)
            conn.execute(
                """UPDATE hebbian_connections
                   SET consolidated = 1, strength = ?
                   WHERE id = ?""",
                (new_strength, row["id"]),
            )
            
            # Add to consolidated paths
            memory_ids = json.dumps(sorted([row["memory_a_id"], row["memory_b_id"]]))
            conn.execute(
                """INSERT INTO consolidated_paths (memory_ids, path_strength, path_type)
                   VALUES (?, ?, 'hebbian')""",
                (memory_ids, new_strength),
            )
            
            consolidated_count += 1
        
        conn.commit()
        
        stats = {"consolidated": consolidated_count}
        logger.info("Muninn: Consolidated %d connections", consolidated_count)
        return stats

    # ─── Statistics and Health ─────────────────────────────────────────────

    def stats(self) -> Dict[str, Any]:
        """Get statistics about the Hebbian memory network."""
        conn = self._get_conn()
        
        total_connections = conn.execute("SELECT COUNT(*) as c FROM hebbian_connections").fetchone()["c"]
        total_activations = conn.execute("SELECT COUNT(*) as c FROM activation_log").fetchone()["c"]
        total_paths = conn.execute("SELECT COUNT(*) as c FROM consolidated_paths").fetchone()["c"]
        
        avg_strength = conn.execute("SELECT AVG(strength) as s FROM hebbian_connections").fetchone()["s"] or 0.0
        max_strength = conn.execute("SELECT MAX(strength) as s FROM hebbian_connections").fetchone()["s"] or 0.0
        
        consolidated = conn.execute("SELECT COUNT(*) as c FROM hebbian_connections WHERE consolidated = 1").fetchone()["c"]
        
        return {
            "total_connections": total_connections,
            "total_activations": total_activations,
            "total_consolidated_paths": total_paths,
            "avg_strength": round(avg_strength, 4) if avg_strength else 0.0,
            "max_strength": round(max_strength, 4) if max_strength else 0.0,
            "consolidated_connections": consolidated,
            "db_path": str(self.db_path),
        }

    def health(self) -> Dict[str, Any]:
        """Check Muninn's health."""
        try:
            s = self.stats()
            return {
                "status": "healthy",
                "connections": s["total_connections"],
                "activations": s["total_activations"],
                "avg_strength": s["avg_strength"],
            }
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}

    def close(self):
        """Close the database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None