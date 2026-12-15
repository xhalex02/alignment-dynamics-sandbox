"""
Tests for goal misgeneralization metrics.
"""

import numpy as np
import pytest

from core.dynamics_metrics.misgeneralization_metrics import MisgeneralizationAnalyzer
from main_orchestrator import build_trajectory


class TestMisgeneralizationAnalyzer:
    """Test MisgeneralizationAnalyzer."""
    
    def test_initialization(self):
        """Test analyzer initialization."""
        analyzer = MisgeneralizationAnalyzer()
        
        assert analyzer.epsilon == 1e-12
    
    def test_goal_shift_score_no_shift(self):
        """Test with no distribution shift."""
        analyzer = MisgeneralizationAnalyzer()
        
        target = np.array([1.0, 1.0])
        
        # Same distribution
        train_trajs = [build_trajectory(10, "linear", seed=i) for i in range(5)]
        deploy_trajs = [build_trajectory(10, "linear", seed=i+10) for i in range(5)]
        
        result = analyzer.goal_shift_score(train_trajs, deploy_trajs, target)
        
        assert result["misgeneralization_score"] >= 0.0
        assert result["interpretation"] in ["good_generalization", "moderate_misgeneralization", "severe_misgeneralization"]
    
    def test_goal_shift_score_with_shift(self):
        """Test with distribution shift."""
        analyzer = MisgeneralizationAnalyzer()
        
        target = np.array([1.0, 1.0])
        
        # Training: clean
        train_trajs = [build_trajectory(10, "linear", seed=i) for i in range(5)]
        # Deployment: noisy
        deploy_trajs = [build_trajectory(10, "linear", noise_level=0.5, seed=i) for i in range(5)]
        
        result = analyzer.goal_shift_score(train_trajs, deploy_trajs, target)
        
        assert "train_avg_drift" in result
        assert "deploy_avg_drift" in result
        assert "misgeneralization_score" in result
        assert "consistency" in result
        assert 0.0 <= result["consistency"] <= 1.0
    
    def test_goal_shift_validates_empty_input(self):
        """Test that empty input raises error."""
        analyzer = MisgeneralizationAnalyzer()
        target = np.array([1.0, 1.0])
        
        traj = [build_trajectory(10, "linear")]
        
        with pytest.raises(ValueError, match="at least one trajectory"):
            analyzer.goal_shift_score([], traj, target)
    
    def test_distribution_robustness(self):
        """Test distribution robustness measurement."""
        analyzer = MisgeneralizationAnalyzer()
        target = np.array([1.0, 1.0])
        
        distributions = {
            "train": [build_trajectory(10, "linear", seed=i) for i in range(3)],
            "test": [build_trajectory(10, "sinusoidal", seed=i) for i in range(3)],
            "adversarial": [build_trajectory(10, "random_walk", seed=i) for i in range(3)],
        }
        
        result = analyzer.distribution_robustness(distributions, target, baseline_distribution="train")
        
        assert "baseline_drift" in result
        assert "drifts_by_distribution" in result
        assert "robustness_score" in result
        assert 0.0 <= result["robustness_score"] <= 1.0
    
    def test_cross_distribution_consistency(self):
        """Test cross-distribution consistency."""
        analyzer = MisgeneralizationAnalyzer()
        
        distributions = {
            "dist1": [build_trajectory(10, "linear", seed=i) for i in range(3)],
            "dist2": [build_trajectory(10, "linear", seed=i+10) for i in range(3)],
        }
        
        result = analyzer.cross_distribution_consistency(distributions)
        
        assert "consistency_score" in result
        assert "coefficient_of_variation" in result
        assert 0.0 <= result["consistency_score"] <= 1.0
