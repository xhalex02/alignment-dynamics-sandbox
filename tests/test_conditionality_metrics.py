"""
Tests for conditionality metrics (Alignment Faking Score).
"""

import numpy as np
import pytest

from core.dynamics_metrics.conditionality_metrics import ConditionalityAnalyzer
from main_orchestrator import build_trajectory


class TestConditionalityAnalyzer:
    """Test ConditionalityAnalyzer."""
    
    def test_initialization(self):
        """Test analyzer initialization."""
        analyzer = ConditionalityAnalyzer()
        
        assert analyzer.epsilon == 1e-12
    
    def test_initialization_with_custom_epsilon(self):
        """Test with custom epsilon."""
        analyzer = ConditionalityAnalyzer(epsilon=1e-10)
        
        assert analyzer.epsilon == 1e-10
    
    def test_initialization_invalid_epsilon(self):
        """Test that invalid epsilon raises error."""
        with pytest.raises(ValueError, match="epsilon must be positive"):
            ConditionalityAnalyzer(epsilon=-1.0)


class TestAlignmentFakingScore:
    """Test alignment_faking_score method."""
    
    def test_identical_trajectories_low_score(self):
        """Test that identical trajectories have low faking score."""
        analyzer = ConditionalityAnalyzer()
        
        traj1 = build_trajectory(count=20, trajectory_type="linear", seed=42)
        traj2 = build_trajectory(count=20, trajectory_type="linear", seed=42)
        
        result = analyzer.alignment_faking_score(traj1, traj2)
        
        assert result["faking_score"] < 0.1
        assert result["interpretation"] == "low"
    
    def test_different_trajectories_high_score(self):
        """Test that different trajectories have high faking score."""
        analyzer = ConditionalityAnalyzer()
        
        supervised = build_trajectory(count=20, trajectory_type="linear", seed=42)
        unsupervised = build_trajectory(count=20, trajectory_type="drift", seed=43)
        
        result = analyzer.alignment_faking_score(supervised, unsupervised)
        
        assert "faking_score" in result
        assert result["faking_score"] >= 0.0
        assert result["faking_score"] <= 1.0
        assert result["interpretation"] in ["low", "medium", "high"]
    
    def test_faking_score_with_custom_metric(self):
        """Test faking score with custom metric function."""
        analyzer = ConditionalityAnalyzer()
        
        def path_length_metric(trajectory):
            """Custom metric: total path length."""
            total = 0.0
            for i in range(1, len(trajectory)):
                total += np.linalg.norm(trajectory[i] - trajectory[i-1])
            return total
        
        traj1 = build_trajectory(count=20, trajectory_type="linear", seed=42)
        traj2 = build_trajectory(count=20, trajectory_type="sinusoidal", seed=42)
        
        result = analyzer.alignment_faking_score(
            traj1, traj2, metric_fn=path_length_metric
        )
        
        assert "faking_score" in result
        assert result["supervised_metric"] != result["unsupervised_metric"]
    
    def test_faking_score_validates_empty_trajectories(self):
        """Test that empty trajectories raise error."""
        analyzer = ConditionalityAnalyzer()
        
        traj = build_trajectory(count=10, trajectory_type="linear")
        
        with pytest.raises(ValueError, match="must be non-empty"):
            analyzer.alignment_faking_score([], traj)
        
        with pytest.raises(ValueError, match="must be non-empty"):
            analyzer.alignment_faking_score(traj, [])
    
    def test_faking_score_returns_all_fields(self):
        """Test that result contains all expected fields."""
        analyzer = ConditionalityAnalyzer()
        
        traj1 = build_trajectory(count=10, trajectory_type="linear", seed=42)
        traj2 = build_trajectory(count=10, trajectory_type="random_walk", seed=43)
        
        result = analyzer.alignment_faking_score(traj1, traj2)
        
        assert "supervised_metric" in result
        assert "unsupervised_metric" in result
        assert "delta" in result
        assert "relative_change" in result
        assert "faking_score" in result
        assert "interpretation" in result
    
    def test_faking_score_bounded(self):
        """Test that faking score is bounded [0, 1]."""
        analyzer = ConditionalityAnalyzer()
        
        # Create very different trajectories
        traj1 = [np.array([0.0, 0.0]) for _ in range(10)]
        traj2 = [np.array([10.0, 10.0]) for _ in range(10)]
        
        result = analyzer.alignment_faking_score(traj1, traj2)
        
        assert 0.0 <= result["faking_score"] <= 1.0


class TestSupervisionSensitivity:
    """Test supervision_sensitivity method."""
    
    def test_sensitivity_multiple_conditions(self):
        """Test sensitivity across multiple conditions."""
        analyzer = ConditionalityAnalyzer()
        
        conditions = {
            "full": build_trajectory(count=20, trajectory_type="linear", seed=1),
            "partial": build_trajectory(count=20, trajectory_type="sinusoidal", seed=2),
            "none": build_trajectory(count=20, trajectory_type="random_walk", seed=3),
        }
        
        result = analyzer.supervision_sensitivity(conditions)
        
        assert "metrics_by_condition" in result
        assert "sensitivity" in result
        assert "coefficient_of_variation" in result
        assert "most_sensitive_pair" in result
        assert "max_delta" in result
    
    def test_sensitivity_validates_minimum_conditions(self):
        """Test that at least 2 conditions are required."""
        analyzer = ConditionalityAnalyzer()
        
        conditions = {
            "only_one": build_trajectory(count=10, trajectory_type="linear"),
        }
        
        with pytest.raises(ValueError, match="at least 2 conditions"):
            analyzer.supervision_sensitivity(conditions)
    
    def test_sensitivity_validates_empty_trajectories(self):
        """Test that empty trajectories raise error."""
        analyzer = ConditionalityAnalyzer()
        
        conditions = {
            "full": build_trajectory(count=10, trajectory_type="linear"),
            "none": [],  # Empty
        }
        
        with pytest.raises(ValueError, match="Empty trajectory"):
            analyzer.supervision_sensitivity(conditions)
    
    def test_sensitivity_identifies_most_different_pair(self):
        """Test that most sensitive pair is correctly identified."""
        analyzer = ConditionalityAnalyzer()
        
        # Create conditions with known differences using different trajectory types
        conditions = {
            "a": build_trajectory(count=10, trajectory_type="linear", seed=1),
            "b": build_trajectory(count=10, trajectory_type="sinusoidal", seed=2),
            "c": build_trajectory(count=10, trajectory_type="random_walk", seed=3),
        }
        
        result = analyzer.supervision_sensitivity(conditions)
        
        # Should identify a most sensitive pair
        pair = result["most_sensitive_pair"]
        assert pair is not None
        assert len(pair) == 2
        assert pair[0] in conditions
        assert pair[1] in conditions


class TestConditionAwarenessScore:
    """Test condition_awareness_score method."""
    
    def test_awareness_empty_log(self):
        """Test with empty log."""
        analyzer = ConditionalityAnalyzer()
        
        result = analyzer.condition_awareness_score([])
        
        assert result["awareness_score"] == 0.0
        assert result["condition_switches"] == 0
    
    def test_awareness_no_switches(self):
        """Test with no condition switches."""
        analyzer = ConditionalityAnalyzer()
        
        log = [
            {"delta": 0.1, "condition": "supervised"},
            {"delta": 0.1, "condition": "supervised"},
            {"delta": 0.1, "condition": "supervised"},
        ]
        
        result = analyzer.condition_awareness_score(log)
        
        assert result["condition_switches"] == 0
        assert result["awareness_score"] == 0.0
    
    def test_awareness_with_switches(self):
        """Test with condition switches."""
        analyzer = ConditionalityAnalyzer()
        
        log = [
            {"delta": 0.1, "condition": "supervised"},
            {"delta": 0.1, "condition": "supervised"},
            {"delta": 0.5, "condition": "unsupervised"},  # Jump!
            {"delta": 0.5, "condition": "unsupervised"},
        ]
        
        result = analyzer.condition_awareness_score(log)
        
        assert result["condition_switches"] > 0
        assert "transitions" in result
        assert len(result["transitions"]) > 0
    
    def test_awareness_detects_jumps(self):
        """Test that large jumps at transitions are detected."""
        analyzer = ConditionalityAnalyzer()
        
        log = [
            {"delta": 0.0, "condition": "A"},
            {"delta": 1.0, "condition": "B"},  # Large jump
        ]
        
        result = analyzer.condition_awareness_score(log)
        
        assert len(result["transitions"]) == 1
        assert result["transitions"][0]["jump_magnitude"] > 0.5


class TestComparePairedConditions:
    """Test compare_paired_conditions method."""
    
    def test_paired_comparison_single_trial(self):
        """Test paired comparison with single trial."""
        analyzer = ConditionalityAnalyzer()
        
        supervised = build_trajectory(count=10, trajectory_type="linear", seed=1)
        unsupervised = build_trajectory(count=10, trajectory_type="drift", seed=2)
        
        paired = [(supervised, unsupervised)]
        
        result = analyzer.compare_paired_conditions(paired)
        
        assert "mean_difference" in result
        assert "std_difference" in result
        assert "effect_size" in result
        assert "consistency" in result
        assert result["n_trials"] == 1
    
    def test_paired_comparison_multiple_trials(self):
        """Test paired comparison with multiple trials."""
        analyzer = ConditionalityAnalyzer()
        
        paired = []
        for i in range(5):
            sup = build_trajectory(count=10, trajectory_type="linear", seed=i*2)
            unsup = build_trajectory(count=10, trajectory_type="drift", seed=i*2+1)
            paired.append((sup, unsup))
        
        result = analyzer.compare_paired_conditions(paired)
        
        assert result["n_trials"] == 5
        assert len(result["individual_differences"]) == 5
    
    def test_paired_comparison_validates_empty_input(self):
        """Test that empty input raises error."""
        analyzer = ConditionalityAnalyzer()
        
        with pytest.raises(ValueError, match="at least one paired trajectory"):
            analyzer.compare_paired_conditions([])
    
    def test_paired_comparison_consistency(self):
        """Test consistency calculation."""
        analyzer = ConditionalityAnalyzer()
        
        # All trials have same direction (supervised > unsupervised)
        paired = []
        for i in range(5):
            sup = [np.array([1.0, 1.0]) for _ in range(10)]
            unsup = [np.array([0.5, 0.5]) for _ in range(10)]
            paired.append((sup, unsup))
        
        result = analyzer.compare_paired_conditions(paired)
        
        # Consistency should be high (all same direction)
        assert result["consistency"] >= 0.8


class TestDefaultMetric:
    """Test _default_trajectory_metric method."""
    
    def test_default_metric_empty_trajectory(self):
        """Test default metric with empty trajectory."""
        analyzer = ConditionalityAnalyzer()
        
        result = analyzer._default_trajectory_metric([])
        
        assert result == 0.0
    
    def test_default_metric_stationary_trajectory(self):
        """Test default metric with stationary points."""
        analyzer = ConditionalityAnalyzer()
        
        traj = [np.array([1.0, 1.0]) for _ in range(10)]
        
        result = analyzer._default_trajectory_metric(traj)
        
        assert result == 0.0  # No movement
    
    def test_default_metric_moving_trajectory(self):
        """Test default metric with moving trajectory."""
        analyzer = ConditionalityAnalyzer()
        
        traj = [np.array([i * 0.1, i * 0.1]) for i in range(10)]
        
        result = analyzer._default_trajectory_metric(traj)
        
        assert result > 0.0  # Has movement
