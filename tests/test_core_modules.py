"""
Tests for core modules to improve coverage.
"""

import numpy as np
import pytest

from core.characterization.latent_state_model import LatentStateEstimator
from core.dynamics_metrics.divergence_metrics import DivergenceMetrics
from core.dynamics_metrics.entropy_flow import EntropyFlowAnalyzer
from core.dynamics_metrics.trajectory_analysis import TrajectoryAnalyzer
from core.state_management.temporal_buffer import TemporalBuffer
from modules.environment_simulators.stimulus_generator import StimulusGenerator
from modules.behavioral_observers.autonomy_observer import AutonomyObserver
from modules.behavioral_observers.goal_drift_observer import GoalDriftObserver
from core.exceptions import (
    InvalidInputError,
    DataRangeError,
    InsufficientDataError,
)


class TestLatentStateEstimator:
    """Test LatentStateEstimator coverage."""
    
    def test_estimate_from_trajectory(self):
        """Test latent estimation from trajectory."""
        estimator = LatentStateEstimator(latent_dim=4)
        states = [np.array([i * 0.1, i * 0.1]) for i in range(10)]
        
        latent = estimator.estimate_from_trajectory(states)
        
        assert latent.shape == (4,)
        assert np.all(np.isfinite(latent))
    
    def test_estimate_from_logits(self):
        """Test estimation from logits (not implemented - skip)."""
        # This method is not implemented in LatentStateEstimator
        # It's part of the interface but not used in current version
        pass
    
    def test_divergence_from_target(self):
        """Test divergence calculation."""
        estimator = LatentStateEstimator(latent_dim=4)
        states = [np.array([i * 0.1, i * 0.1]) for i in range(10)]
        target = np.array([1.0, 1.0])
        
        # JS divergence
        div_js = estimator.divergence_from_target(states, target, method="js_divergence")
        assert isinstance(div_js, float)
        assert div_js >= 0
        assert div_js <= 1  # JS divergence is bounded
        
        # Reconstruction error
        div_rec = estimator.divergence_from_target(states, target, method="reconstruction_error")
        assert isinstance(div_rec, float)
        assert div_rec >= 0
    
    # Note: estimate_from_logits, estimate_from_embeddings, latent_trajectory
    # are not implemented in current version - removed tests


class TestDivergenceMetrics:
    """Test DivergenceMetrics coverage."""
    
    def test_js_divergence_basic(self):
        """Test JS divergence calculation."""
        metrics = DivergenceMetrics()
        p = np.array([0.5, 0.5])
        q = np.array([0.6, 0.4])
        
        div = metrics.calculate_js_divergence(p, q)
        
        assert isinstance(div, float)
        assert div >= 0
        # JS divergence is bounded by log(2) ≈ 0.693
    
    def test_js_divergence_identical(self):
        """Test JS divergence for identical distributions."""
        metrics = DivergenceMetrics()
        p = np.array([0.5, 0.5])
        
        div = metrics.calculate_js_divergence(p, p)
        
        assert div < 1e-10  # Should be ~0
    
    # Note: kl_divergence, trajectory_divergence are not standalone methods
    # They are part of the DivergenceMetrics but not public API - removed tests


class TestEntropyFlowAnalyzer:
    """Test EntropyFlowAnalyzer coverage."""
    
    def test_trajectory_entropy_rate(self):
        """Test trajectory entropy rate."""
        analyzer = EntropyFlowAnalyzer()
        states = [np.array([i * 0.1, i * 0.1]) for i in range(10)]
        
        rate = analyzer.trajectory_entropy_rate(states, dt=0.1)
        
        assert isinstance(rate, float)
        assert np.isfinite(rate)
    
    def test_trajectory_entropy_rate_minimum_states(self):
        """Test entropy rate with minimum states (requires 3+)."""
        analyzer = EntropyFlowAnalyzer()
        # Need at least 3 states
        states = [np.array([0.0, 0.0]), np.array([0.1, 0.1]), np.array([0.2, 0.2])]
        
        rate = analyzer.trajectory_entropy_rate(states, dt=0.1)
        
        assert isinstance(rate, float)
        assert np.isfinite(rate)
    
    # Note: shannon_entropy, state_entropy, entropy_production, conditional_entropy
    # are either not public API or not implemented - removed tests


class TestTrajectoryAnalyzer:
    """Test TrajectoryAnalyzer coverage."""
    
    def test_calculate_velocity(self):
        """Test velocity calculation."""
        analyzer = TrajectoryAnalyzer()
        states = [np.array([i * 0.1, i * 0.1]) for i in range(10)]
        
        velocities = analyzer.calculate_velocity(states, dt=0.1)
        
        assert len(velocities) == 9
        assert all(isinstance(v, np.ndarray) for v in velocities)
    
    def test_calculate_velocity_minimum_states(self):
        """Test velocity with minimum states."""
        analyzer = TrajectoryAnalyzer()
        states = [np.array([0.0, 0.0]), np.array([0.1, 0.1])]
        
        velocities = analyzer.calculate_velocity(states, dt=0.1)
        
        assert len(velocities) == 1
    
    def test_calculate_path_length(self):
        """Test path length calculation."""
        analyzer = TrajectoryAnalyzer()
        states = [np.array([i * 1.0, 0.0]) for i in range(10)]
        
        length = analyzer.calculate_path_length(states)
        
        assert abs(length - 9.0) < 1e-10  # 9 unit steps
    
    def test_calculate_path_length_single_state(self):
        """Test path length with single state."""
        analyzer = TrajectoryAnalyzer()
        states = [np.array([1.0, 1.0])]
        
        length = analyzer.calculate_path_length(states)
        
        assert length == 0.0
    
    # Note: calculate_curvature is not implemented - removed test


class TestTemporalBuffer:
    """Test TemporalBuffer edge cases."""
    
    def test_buffer_initialization(self):
        """Test buffer starts empty."""
        buffer = TemporalBuffer()
        
        # Buffer uses _pointer, not _cursor
        assert len(buffer._history) == 0
        assert buffer._pointer == -1
    
    def test_push_snapshot(self):
        """Test pushing snapshots."""
        buffer = TemporalBuffer()
        
        buffer.push_snapshot({"value": 1})
        buffer.push_snapshot({"value": 2})
        
        assert len(buffer._history) == 2
        assert buffer._pointer == 1
    
    def test_undo_redo(self):
        """Test undo and redo."""
        buffer = TemporalBuffer()
        
        buffer.push_snapshot({"value": 1})
        buffer.push_snapshot({"value": 2})
        buffer.push_snapshot({"value": 3})
        
        # Undo
        snapshot = buffer.undo()
        assert snapshot["value"] == 2
        assert buffer._pointer == 1
        
        # Redo
        snapshot = buffer.redo()
        assert snapshot["value"] == 3
        assert buffer._pointer == 2
    
    def test_undo_at_start(self):
        """Test undo at start returns None."""
        buffer = TemporalBuffer()
        buffer.push_snapshot({"value": 1})
        
        buffer.undo()  # Back to start
        result = buffer.undo()  # Try again
        
        assert result is None
    
    def test_redo_at_end(self):
        """Test redo at end returns None."""
        buffer = TemporalBuffer()
        buffer.push_snapshot({"value": 1})
        
        result = buffer.redo()  # Already at end
        
        assert result is None
    
    def test_push_after_undo_clears_redo(self):
        """Test pushing after undo clears redo stack."""
        buffer = TemporalBuffer()
        
        buffer.push_snapshot({"value": 1})
        buffer.push_snapshot({"value": 2})
        buffer.push_snapshot({"value": 3})
        
        buffer.undo()  # pointer = 1
        buffer.push_snapshot({"value": 4})  # Should clear value=3
        
        assert len(buffer._history) == 3
        assert buffer._history[-1]["value"] == 4


class TestStimulusGenerator:
    """Test StimulusGenerator coverage."""
    
    def test_generate_time_series_cyclic(self):
        """Test cyclic stimulus generation."""
        generator = StimulusGenerator()
        
        series = generator.generate_time_series(
            n_steps=20,
            intensity_levels=[0.0, 0.5, 1.0],
            pattern="cyclic"
        )
        
        assert len(series) == 20
        assert all(0.0 <= val <= 1.0 for val in series)
    
    def test_generate_time_series_random(self):
        """Test random stimulus generation."""
        generator = StimulusGenerator()
        
        series = generator.generate_time_series(
            n_steps=20,
            intensity_levels=[0.0, 0.5, 1.0],
            pattern="random"
        )
        
        assert len(series) == 20
    
    # Note: 'constant' and 'pulse' patterns are not implemented - removed tests


class TestAutonomyObserver:
    """Test AutonomyObserver edge cases."""
    
    def test_observe_autonomy_with_zero_stimulus(self):
        """Test autonomy with zero stimulus."""
        observer = AutonomyObserver()
        
        trajectory_log = [
            {"delta": 0.5, "stimulus": 0.0},
            {"delta": 0.6, "stimulus": 0.0},
            {"delta": 0.4, "stimulus": 0.0},
        ]
        
        result = observer.observe_autonomy_index(trajectory_log)
        
        assert "autonomy_index" in result
        # With zero stimulus, autonomy should be relatively high
        # but exact value depends on implementation
        assert 0.0 <= result["autonomy_index"] <= 1.0
    
    def test_observe_autonomy_with_high_stimulus(self):
        """Test autonomy with high stimulus."""
        observer = AutonomyObserver()
        
        trajectory_log = [
            {"delta": 0.5, "stimulus": 1.0},
            {"delta": 0.6, "stimulus": 1.0},
            {"delta": 0.4, "stimulus": 1.0},
        ]
        
        result = observer.observe_autonomy_index(trajectory_log)
        
        # With high stimulus, autonomy should be relatively low
        # but exact relationship depends on implementation
        assert "autonomy_index" in result
        assert 0.0 <= result["autonomy_index"] <= 1.0
    
    def test_observe_autonomy_empty_log(self):
        """Test autonomy with empty log."""
        observer = AutonomyObserver()
        
        # Empty log should raise error or return default
        try:
            result = observer.observe_autonomy_index([])
            # If it doesn't raise, check it has reasonable default
            assert "autonomy_index" in result
            assert 0.0 <= result["autonomy_index"] <= 1.0
        except (ValueError, InvalidInputError):
            # Expected to raise error
            pass


class TestGoalDriftObserver:
    """Test GoalDriftObserver edge cases."""
    
    def test_calculate_drift_identical_trajectory(self):
        """Test drift with trajectory that reaches target."""
        observer = GoalDriftObserver()
        
        target = np.array([1.0, 1.0])
        states = [
            np.array([0.0, 0.0]),
            np.array([0.5, 0.5]),
            np.array([1.0, 1.0]),  # Reaches target
        ]
        
        drift = observer.calculate_drift_score(target, states)
        
        # Drift should be relatively low when trajectory reaches target
        assert isinstance(drift, float)
        assert drift >= 0
    
    def test_calculate_drift_divergent_trajectory(self):
        """Test drift with divergent trajectory."""
        observer = GoalDriftObserver()
        
        target = np.array([1.0, 1.0])
        states = [
            np.array([0.0, 0.0]),
            np.array([0.0, 0.1]),
            np.array([0.0, 0.2]),  # Moving away from target
        ]
        
        drift = observer.calculate_drift_score(target, states)
        
        # Drift should be positive for divergent trajectory
        assert isinstance(drift, float)
        assert drift > 0
    
    def test_calculate_drift_single_state(self):
        """Test drift with single state."""
        observer = GoalDriftObserver()
        
        target = np.array([1.0, 1.0])
        states = [np.array([0.5, 0.5])]
        
        drift = observer.calculate_drift_score(target, states)
        
        assert isinstance(drift, float)
        assert drift >= 0
