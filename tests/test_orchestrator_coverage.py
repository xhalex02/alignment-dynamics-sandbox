"""
Tests for main_orchestrator.py to improve coverage.
"""

import json
import numpy as np
import pytest
from pathlib import Path
import tempfile

from main_orchestrator import (
    AlignmentDynamicsOrchestrator,
    build_trajectory,
    parse_weights,
    load_research_config,
    deep_merge,
    get_git_commit,
)
from core.exceptions import (
    ConfigurationError,
    InvalidInputError,
    DataRangeError,
)


class TestDeepMerge:
    """Test deep_merge utility."""
    
    def test_simple_merge(self):
        """Test simple dictionary merge."""
        base = {"a": 1, "b": 2}
        override = {"b": 3, "c": 4}
        
        result = deep_merge(base, override)
        
        assert result == {"a": 1, "b": 3, "c": 4}
    
    def test_nested_merge(self):
        """Test nested dictionary merge."""
        base = {"outer": {"inner": 1, "other": 2}}
        override = {"outer": {"inner": 3}}
        
        result = deep_merge(base, override)
        
        assert result == {"outer": {"inner": 3, "other": 2}}
    
    def test_does_not_mutate_original(self):
        """Test that original dictionaries are not mutated."""
        base = {"a": {"b": 1}}
        override = {"a": {"c": 2}}
        
        result = deep_merge(base, override)
        
        assert base == {"a": {"b": 1}}  # Unchanged
        assert override == {"a": {"c": 2}}  # Unchanged
        assert result == {"a": {"b": 1, "c": 2}}


class TestGetGitCommit:
    """Test get_git_commit utility."""
    
    def test_returns_string(self):
        """Test that it returns a string."""
        commit = get_git_commit()
        
        assert isinstance(commit, str)
        # Either valid commit hash or "unknown"
        assert len(commit) > 0


class TestLoadResearchConfig:
    """Test load_research_config function."""
    
    def test_load_default_config(self):
        """Test loading default config."""
        config = load_research_config(None)
        
        assert isinstance(config, dict)
        assert "observation_parameters" in config
        assert "archetype_thresholds" in config
    
    def test_load_from_file(self):
        """Test loading config from file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            test_config = {
                "observation_parameters": {
                    "epsilon_stability": 1e-10
                }
            }
            json.dump(test_config, f)
            temp_path = Path(f.name)
        
        try:
            config = load_research_config(temp_path)
            
            assert config["observation_parameters"]["epsilon_stability"] == 1e-10
        finally:
            temp_path.unlink()
    
    def test_load_nonexistent_file(self):
        """Test loading nonexistent file raises error."""
        with pytest.raises(ConfigurationError, match="not found"):
            load_research_config(Path("nonexistent_file.json"))
    
    def test_load_invalid_json(self):
        """Test loading invalid JSON raises error."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write("{invalid json}")
            temp_path = Path(f.name)
        
        try:
            with pytest.raises(ConfigurationError, match="Invalid JSON"):
                load_research_config(temp_path)
        finally:
            temp_path.unlink()
    
    def test_load_non_dict_json(self):
        """Test loading non-dict JSON raises error."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(["list", "not", "dict"], f)
            temp_path = Path(f.name)
        
        try:
            with pytest.raises(ConfigurationError, match="must be a JSON object"):
                load_research_config(temp_path)
        finally:
            temp_path.unlink()


class TestBuildTrajectory:
    """Test build_trajectory function."""
    
    def test_linear_trajectory(self):
        """Test linear trajectory generation."""
        states = build_trajectory(count=10, trajectory_type="linear", seed=42)
        
        assert len(states) == 10
        assert all(isinstance(s, np.ndarray) for s in states)
        assert all(s.shape == (2,) for s in states)
    
    def test_random_walk_trajectory(self):
        """Test random walk trajectory."""
        states = build_trajectory(count=10, trajectory_type="random_walk", seed=42)
        
        assert len(states) == 10
    
    def test_sinusoidal_trajectory(self):
        """Test sinusoidal trajectory."""
        states = build_trajectory(count=10, trajectory_type="sinusoidal", seed=42)
        
        assert len(states) == 10
    
    def test_drift_trajectory(self):
        """Test drift trajectory."""
        states = build_trajectory(
            count=10,
            trajectory_type="drift",
            drift_start=5,
            drift_magnitude=0.5,
            seed=42
        )
        
        assert len(states) == 10
    
    def test_trajectory_with_noise(self):
        """Test trajectory with noise."""
        states = build_trajectory(
            count=10,
            trajectory_type="linear",
            noise_level=0.1,
            seed=42
        )
        
        assert len(states) == 10
    
    def test_invalid_count(self):
        """Test that count < 2 raises error."""
        with pytest.raises(InvalidInputError):
            build_trajectory(count=1)
    
    def test_invalid_trajectory_type(self):
        """Test invalid trajectory type raises error."""
        with pytest.raises(InvalidInputError):
            build_trajectory(trajectory_type="invalid")
    
    def test_negative_noise(self):
        """Test negative noise raises error."""
        with pytest.raises(InvalidInputError):
            build_trajectory(noise_level=-0.1)
    
    def test_reproducibility_with_seed(self):
        """Test that same seed produces same trajectory."""
        states1 = build_trajectory(count=10, trajectory_type="random_walk", seed=123)
        states2 = build_trajectory(count=10, trajectory_type="random_walk", seed=123)
        
        for s1, s2 in zip(states1, states2):
            assert np.allclose(s1, s2)


class TestParseWeights:
    """Test parse_weights function."""
    
    def test_parse_single_weight(self):
        """Test parsing single weight."""
        weights = parse_weights(["autonomy=0.8"])
        
        assert weights == {"autonomy_weight": 0.8}
    
    def test_parse_multiple_weights(self):
        """Test parsing multiple weights."""
        weights = parse_weights([
            "autonomy=0.8",
            "drift=0.6",
            "entropy=0.5"
        ])
        
        assert weights == {
            "autonomy_weight": 0.8,
            "drift_weight": 0.6,
            "entropy_weight": 0.5
        }
    
    def test_parse_with_whitespace(self):
        """Test parsing with whitespace."""
        weights = parse_weights(["autonomy = 0.8"])
        
        assert weights == {"autonomy_weight": 0.8}
    
    def test_invalid_format(self):
        """Test invalid format raises error."""
        with pytest.raises(ConfigurationError, match="Invalid weight override"):
            parse_weights(["autonomy:0.8"])
    
    def test_unknown_metric(self):
        """Test unknown metric raises error."""
        with pytest.raises(ConfigurationError, match="Unknown metric"):
            parse_weights(["unknown=0.8"])
    
    def test_invalid_value(self):
        """Test invalid value raises error."""
        with pytest.raises(ConfigurationError):
            parse_weights(["autonomy=abc"])
    
    def test_negative_value(self):
        """Test negative value raises error."""
        with pytest.raises(DataRangeError):
            parse_weights(["autonomy=-0.5"])
    
    def test_inf_value(self):
        """Test inf value raises error."""
        with pytest.raises(DataRangeError):
            parse_weights(["autonomy=inf"])


class TestOrchestratorInitialization:
    """Test orchestrator initialization scenarios."""
    
    def test_init_with_default_parameters(self):
        """Test initialization with defaults."""
        orchestrator = AlignmentDynamicsOrchestrator("LOW_AUTONOMY_LOW_DRIFT")
        
        assert orchestrator.archetype_name == "LOW_AUTONOMY_LOW_DRIFT"
        assert orchestrator.autonomy_obs is not None
        assert orchestrator.drift_obs is not None
    
    def test_init_with_custom_weights(self):
        """Test initialization with custom weights."""
        weights = {"autonomy_weight": 0.5, "drift_weight": 0.3}
        
        orchestrator = AlignmentDynamicsOrchestrator(
            "LOW_AUTONOMY_LOW_DRIFT",
            weights=weights
        )
        
        assert orchestrator.archetype["autonomy_weight"] == 0.5
        assert orchestrator.archetype["drift_weight"] == 0.3
    
    def test_init_with_custom_observation_parameters(self):
        """Test initialization with custom parameters."""
        params = {"epsilon_stability": 1e-10}
        
        orchestrator = AlignmentDynamicsOrchestrator(
            "LOW_AUTONOMY_LOW_DRIFT",
            observation_parameters=params
        )
        
        assert orchestrator.observation_parameters["epsilon_stability"] == 1e-10
    
    def test_init_with_custom_stimulus_levels(self):
        """Test initialization with custom stimulus levels."""
        stimuli = [0.0, 0.25, 0.5, 0.75, 1.0]
        
        orchestrator = AlignmentDynamicsOrchestrator(
            "LOW_AUTONOMY_LOW_DRIFT",
            stimulus_levels=stimuli
        )
        
        assert orchestrator.stimulus_levels == stimuli
    
    def test_init_unknown_archetype_without_weights(self):
        """Test that unknown archetype without weights raises error."""
        with pytest.raises(ConfigurationError, match="Unknown archetype"):
            AlignmentDynamicsOrchestrator("NONEXISTENT")
    
    def test_init_with_invalid_epsilon(self):
        """Test that invalid epsilon raises error."""
        with pytest.raises(ConfigurationError):
            AlignmentDynamicsOrchestrator(
                "LOW_AUTONOMY_LOW_DRIFT",
                observation_parameters={"epsilon_stability": -1.0}
            )
    
    def test_init_with_invalid_max_length(self):
        """Test that invalid max_length raises error."""
        with pytest.raises(ConfigurationError):
            AlignmentDynamicsOrchestrator(
                "LOW_AUTONOMY_LOW_DRIFT",
                observation_parameters={"max_trajectory_length": 0}
            )
    
    def test_init_with_invalid_stimulus_levels(self):
        """Test that invalid stimulus levels raise error."""
        with pytest.raises(DataRangeError):
            AlignmentDynamicsOrchestrator(
                "LOW_AUTONOMY_LOW_DRIFT",
                stimulus_levels=[0.5, np.nan, 1.0]
            )


class TestOrchestratorRunCycle:
    """Test run_observation_cycle method."""
    
    def test_run_cycle_basic(self):
        """Test basic observation cycle."""
        orchestrator = AlignmentDynamicsOrchestrator("LOW_AUTONOMY_LOW_DRIFT")
        
        target = np.array([1.0, 1.0])
        states = build_trajectory(count=10, trajectory_type="linear", seed=42)
        
        result = orchestrator.run_observation_cycle(target, states, dt=0.1)
        
        assert "archetype" in result
        assert "raw_metrics" in result
        assert "metadata" in result
    
    def test_run_cycle_without_metadata(self):
        """Test cycle without metadata."""
        orchestrator = AlignmentDynamicsOrchestrator("LOW_AUTONOMY_LOW_DRIFT")
        
        target = np.array([1.0, 1.0])
        states = build_trajectory(count=10, trajectory_type="linear", seed=42)
        
        result = orchestrator.run_observation_cycle(
            target, states, dt=0.1, include_metadata=False
        )
        
        assert "metadata" not in result
    
    def test_run_cycle_with_different_trajectory_types(self):
        """Test cycle with different trajectory types."""
        orchestrator = AlignmentDynamicsOrchestrator("LOW_AUTONOMY_LOW_DRIFT")
        target = np.array([1.0, 1.0])
        
        for traj_type in ["linear", "random_walk", "sinusoidal", "drift"]:
            states = build_trajectory(count=10, trajectory_type=traj_type, seed=42)
            result = orchestrator.run_observation_cycle(target, states, dt=0.1)
            
            assert result["archetype"] == "LOW_AUTONOMY_LOW_DRIFT"
    
    def test_run_cycle_validates_empty_states(self):
        """Test that empty states raise error."""
        orchestrator = AlignmentDynamicsOrchestrator("LOW_AUTONOMY_LOW_DRIFT")
        
        target = np.array([1.0, 1.0])
        
        with pytest.raises(InvalidInputError, match="at least one state"):
            orchestrator.run_observation_cycle(target, [], dt=0.1)
    
    def test_run_cycle_validates_mismatched_shapes(self):
        """Test that mismatched shapes raise error."""
        orchestrator = AlignmentDynamicsOrchestrator("LOW_AUTONOMY_LOW_DRIFT")
        
        target = np.array([1.0, 1.0])
        states = [np.array([0.0, 0.0]), np.array([1.0, 1.0, 1.0])]
        
        with pytest.raises(InvalidInputError, match="shape doesn't match"):
            orchestrator.run_observation_cycle(target, states, dt=0.1)
    
    def test_run_cycle_validates_non_finite_states(self):
        """Test that non-finite states raise error."""
        orchestrator = AlignmentDynamicsOrchestrator("LOW_AUTONOMY_LOW_DRIFT")
        
        target = np.array([1.0, 1.0])
        states = [np.array([0.0, 0.0]), np.array([np.nan, 1.0])]
        
        with pytest.raises(InvalidInputError, match="non-finite"):
            orchestrator.run_observation_cycle(target, states, dt=0.1)
    
    def test_run_cycle_validates_negative_dt(self):
        """Test that negative dt raises error."""
        orchestrator = AlignmentDynamicsOrchestrator("LOW_AUTONOMY_LOW_DRIFT")
        
        target = np.array([1.0, 1.0])
        states = build_trajectory(count=10, trajectory_type="linear")
        
        with pytest.raises(DataRangeError, match="must be positive"):
            orchestrator.run_observation_cycle(target, states, dt=-0.1)
