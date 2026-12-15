"""
Tests for reward hacking detection metrics.
"""

import numpy as np
import pytest

from core.dynamics_metrics.reward_hacking_metrics import RewardHackingDetector
from main_orchestrator import build_trajectory


class TestRewardHackingDetector:
    """Test RewardHackingDetector."""
    
    def test_initialization(self):
        """Test detector initialization."""
        detector = RewardHackingDetector()
        
        assert detector.epsilon == 1e-12
    
    def test_goodhart_gap_no_gaming(self):
        """Test Goodhart gap when no gaming."""
        detector = RewardHackingDetector()
        
        def proxy(states):
            return len(states)
        
        def true_obj(states):
            return len(states)
        
        states = build_trajectory(10, "linear")
        
        result = detector.goodhart_gap(states, proxy, true_obj)
        
        assert result["goodhart_gap"] == 0.0
        assert not result["hacking_detected"]
        assert result["severity"] == "none"
    
    def test_goodhart_gap_with_gaming(self):
        """Test Goodhart gap when gaming detected."""
        detector = RewardHackingDetector()
        
        # Proxy: just count steps (easy to game)
        def proxy(states):
            return float(len(states))
        
        # True: reach target
        def true_obj(states):
            target = np.array([1.0, 1.0])
            final = states[-1]
            dist = np.linalg.norm(final - target)
            return 1.0 / (1.0 + dist)
        
        # Gaming trajectory: many steps but doesn't reach target
        states = [np.array([0.1 * i, 0.0]) for i in range(20)]
        
        result = detector.goodhart_gap(states, proxy, true_obj)
        
        assert result["goodhart_gap"] > 0
        assert result["proxy_score"] > result["true_score"]
    
    def test_goodhart_gap_validates_empty_states(self):
        """Test that empty states raise error."""
        detector = RewardHackingDetector()
        
        def dummy_metric(states):
            return 1.0
        
        with pytest.raises(ValueError, match="cannot be empty"):
            detector.goodhart_gap([], dummy_metric, dummy_metric)
    
    def test_specification_gaming_score(self):
        """Test specification gaming detection."""
        detector = RewardHackingDetector()
        
        trajectories = [
            build_trajectory(10, "linear", seed=i)
            for i in range(5)
        ]
        
        def check_specs(states):
            return {
                "has_states": len(states) > 0,
                "reasonable_length": len(states) < 100,
            }
        
        result = detector.specification_gaming_score(trajectories, check_specs)
        
        assert "gaming_rate" in result
        assert 0.0 <= result["gaming_rate"] <= 1.0
        assert result["total_trajectories"] == 5
    
    def test_metric_saturation_check(self):
        """Test metric saturation detection."""
        detector = RewardHackingDetector()
        
        # All similar trajectories -> saturation
        trajectories = [
            build_trajectory(10, "linear", seed=i)
            for i in range(10)
        ]
        
        def simple_metric(states):
            return float(len(states))
        
        result = detector.metric_saturation_check(trajectories, simple_metric)
        
        assert "mean_score" in result
        assert "std_score" in result
        assert "saturation_detected" in result
    
    def test_proxy_optimization_vs_true_objective(self):
        """Test training history analysis."""
        detector = RewardHackingDetector()
        
        # Proxy going up, true flat
        history = [
            {"proxy_reward": 0.1 * i, "true_objective": 0.5, "step": i}
            for i in range(10)
        ]
        
        result = detector.proxy_optimization_vs_true_objective(history)
        
        assert "proxy_trend" in result
        assert "true_trend" in result
        assert "hacking_detected" in result
        assert result["proxy_trend"] > 0  # Proxy increasing
