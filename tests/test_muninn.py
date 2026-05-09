"""Tests for Muninn — Hebbian Learning Memory."""

import os
import tempfile
from pathlib import Path

import pytest

from muninn.config import MuninnConfig
from muninn.core import HebbianMemory


@pytest.fixture
def muninn(tmp_path):
    """Create a Muninn instance with a temporary database."""
    config = MuninnConfig(db_path=str(tmp_path / "test_muninn.db"))
    memory = HebbianMemory(config)
    yield memory
    memory.close()


class TestHebbianMemory:
    """Test the core Hebbian learning operations."""

    def test_init_creates_db(self, muninn):
        """Database should be created on init."""
        assert Path(muninn.config.db_path).exists()

    def test_single_activation(self, muninn):
        """Activating a single memory should log it."""
        muninn.activate(memory_id=1)
        stats = muninn.stats()
        assert stats["total_activations"] == 1
        assert stats["total_connections"] == 0  # No co-activation

    def test_co_activation_creates_connection(self, muninn):
        """Co-activating two memories should create a Hebbian connection."""
        connections = muninn.activate_batch([1, 2])
        assert connections == 1  # One connection created
        
        associations = muninn.get_associations(1)
        assert len(associations) == 1
        assert associations[0]["id"] == 2
        assert associations[0]["strength"] > 0

    def test_co_activation_strengthens(self, muninn):
        """Repeated co-activation should strengthen the connection."""
        muninn.activate_batch([1, 2])
        first_strength = muninn.get_associations(1)[0]["strength"]
        
        muninn.activate_batch([1, 2])
        second_strength = muninn.get_associations(1)[0]["strength"]
        
        assert second_strength > first_strength

    def test_co_activation_three_memories(self, muninn):
        """Co-activating 3 memories should create 3 connections (C(3,2))."""
        connections = muninn.activate_batch([1, 2, 3])
        assert connections == 3
        
        # Each memory should be associated with the other two
        assert len(muninn.get_associations(1)) == 2
        assert len(muninn.get_associations(2)) == 2
        assert len(muninn.get_associations(3)) == 2

    def test_emotional_boost(self, muninn):
        """High emotional valence should create stronger connections."""
        # Neutral activation
        muninn.activate_batch([1, 2], emotional_valence=0.0)
        neutral_strength = muninn.get_associations(1)[0]["strength"]
        
        # Create fresh connections with high emotion
        muninn.activate_batch([3, 4], emotional_valence=0.9)
        emotional_strength = muninn.get_associations(3)[0]["strength"]
        
        # Emotional should be stronger
        assert emotional_strength > neutral_strength

    def test_min_strength_filter(self, muninn):
        """get_associations should filter by minimum strength."""
        muninn.activate_batch([1, 2])  # Creates a weak connection
        
        # Below the strength
        results = muninn.get_associations(1, min_strength=1.0)
        assert len(results) == 0
        
        # At the strength
        results = muninn.get_associations(1, min_strength=0.0)
        assert len(results) == 1

    def test_decay_reduces_strength(self, muninn):
        """Decay should reduce connection strengths."""
        # Boost the connection significantly first
        for _ in range(10):
            muninn.activate_batch([1, 2])
        initial_strength = muninn.get_associations(1)[0]["strength"]
        assert initial_strength > 0.3  # Should have built up strength
        
        # Decay by 30 days (should reduce strength)
        muninn.decay(days=30)
        
        new_strength = muninn.get_associations(1, min_strength=0.0)[0]["strength"]
        assert new_strength < initial_strength

    def test_pruning_removes_weak(self, muninn):
        """Connections below pruning threshold should be removed."""
        muninn.activate_batch([1, 2])
        
        # Decay aggressively: 100 cycles of 30 days each
        # This should push strength well below the pruning threshold
        for _ in range(100):
            muninn.decay(days=30)
        
        # All connections should be pruned now
        associations = muninn.get_associations(1, min_strength=0.0)
        assert len(associations) == 0

    def test_consolidation(self, muninn):
        """Strong connections should be consolidated."""
        # Repeatedly co-activate to build strength
        for _ in range(20):
            muninn.activate_batch([1, 2])
        
        result = muninn.consolidate()
        assert result["consolidated"] >= 1
        
        stats = muninn.stats()
        assert stats["consolidated_connections"] >= 1
        assert stats["total_consolidated_paths"] >= 1

    def test_transitive_associations(self, muninn):
        """Should find transitive associations (A→B→C)."""
        # Create chain: 1→2→3
        muninn.activate_batch([1, 2])
        muninn.activate_batch([2, 3])
        
        # Ask for transitive associations from 1
        results = muninn.get_transitive_associations(1, max_depth=2)
        assert len(results) >= 1
        
        # Should find 3 via path through 2
        ids = {r["id"] for r in results}
        assert 3 in ids

    def test_stats(self, muninn):
        """Stats should return valid numbers."""
        muninn.activate_batch([1, 2, 3])
        stats = muninn.stats()
        
        assert stats["total_connections"] == 3
        assert stats["total_activations"] == 3
        assert stats["avg_strength"] > 0
        assert stats["max_strength"] > 0

    def test_health(self, muninn):
        """Health check should return healthy status."""
        health = muninn.health()
        assert health["status"] == "healthy"
        assert "connections" in health

    def test_id_ordering_enforced(self, muninn):
        """Connections should always store smaller ID first."""
        muninn.activate_batch([5, 3])  # Pass in reverse order
        
        # The connection should be stored as (3, 5)
        conn = muninn._get_conn().execute(
            "SELECT memory_a_id, memory_b_id FROM hebbian_connections"
        ).fetchone()
        assert conn["memory_a_id"] == 3
        assert conn["memory_b_id"] == 5

    def test_close_and_reopen(self, tmp_path):
        """Database should persist after close and reopen."""
        config = MuninnConfig(db_path=str(tmp_path / "test_reopen.db"))
        
        # Create and populate
        mem1 = HebbianMemory(config)
        mem1.activate_batch([1, 2, 3])
        stats1 = mem1.stats()
        mem1.close()
        
        # Reopen and verify
        mem2 = HebbianMemory(config)
        stats2 = mem2.stats()
        mem2.close()
        
        assert stats2["total_connections"] == stats1["total_connections"]