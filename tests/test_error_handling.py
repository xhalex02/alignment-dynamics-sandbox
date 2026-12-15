"""
Tests for error handling and validation.
"""

import numpy as np
import pytest

from core.exceptions import (
    AlignmentDynamicsError,
    ConfigurationError,
    InvalidInputError,
    DataShapeError,
    DataRangeError,
    validate_not_none,
    validate_positive,
    validate_range,
)
from core.validation import (
    InputValidator,
    validate_states_array,
    validate_probability_distribution,
    validate_trajectory_type,
    validate_window_size,
)
from main_orchestrator import (
    AlignmentDynamicsOrchestrator,
    build_trajectory,
    parse_weights,
)


class TestExceptions:
    """Test custom exception classes."""
    
    def test_base_exception_with_details(self):
        exc = AlignmentDynamicsError("Test error", details={"key": "value"})
        assert exc.message == "Test error"
        assert exc.details == {"key": "value"}
        assert "key=value" in str(exc)
    
    def test_configuration_error(self):
        with pytest.raises(ConfigurationError, match="Invalid config"):
            raise ConfigurationError("Invalid config", details={"param": "test"})
    
    def test_invalid_input_error(self):
        with pytest.raises(InvalidInputError):
            raise InvalidInputError("Bad input")
    
    def test_data_shape_error(self):
        with pytest.raises(DataShapeError):
            raise DataShapeError("Wrong shape")
    
    def test_data_range_error(self):
        with pytest.raises(DataRangeError):
            raise DataRangeError("Out of range")


class TestValidationUtilities:
    """Test validation utility functions."""
    
    def test_validate_not_none_success(self):
        result = validate_not_none(42, "test_value")
        assert result == 42
    
    def test_validate_not_none_fails(self):
        with pytest.raises(InvalidInputError, match="cannot be None"):
            validate_not_none(None, "test_value")
    
    def test_validate_positive_success(self):
        result = validate_positive(1.5, "test_value")
        assert result == 1.5
    
    def test_validate_positive_fails_zero(self):
        with pytest.raises(DataRangeError, match="must be positive"):
            validate_positive(0.0, "test_value")
    
    def test_validate_positive_fails_negative(self):
        with pytest.raises(DataRangeError):
            validate_positive(-1.0, "test_value")
    
    def test_validate_range_success(self):
        result = validate_range(5.0, 0.0, 10.0, "test_value")
        assert result == 5.0
    
    def test_validate_range_fails_below(self):
        with pytest.raises(DataRangeError, match="between 0.0 and 10.0"):
            validate_range(-1.0, 0.0, 10.0, "test_value")
    
    def test_validate_range_fails_above(self):
        with pytest.raises(DataRangeError):
            validate_range(11.0, 0.0, 10.0, "test_value")


class TestInputValidator:
    """Test fluent InputValidator API."""
    
    def test_not_none(self):
        validator = InputValidator()
        result = validator.validate(42, "value").not_none().get()
        assert result == 42
    
    def test_not_none_fails(self):
        validator = InputValidator()
        with pytest.raises(InvalidInputError):
            validator.validate(None, "value").not_none()
    
    def test_is_type(self):
        validator = InputValidator()
        result = validator.validate(42, "value").is_type(int).get()
        assert result == 42
    
    def test_is_type_fails(self):
        validator = InputValidator()
        with pytest.raises(InvalidInputError, match="must be of type int"):
            validator.validate("hello", "value").is_type(int)
    
    def test_is_numpy_array(self):
        validator = InputValidator()
        result = validator.validate([1, 2, 3], "arr").is_numpy_array().get()
        assert isinstance(result, np.ndarray)
    
    def test_has_shape(self):
        validator = InputValidator()
        arr = np.array([[1, 2], [3, 4]])
        result = validator.validate(arr, "matrix").has_shape((2, 2)).get()
        assert result.shape == (2, 2)
    
    def test_has_shape_with_wildcard(self):
        validator = InputValidator()
        arr = np.array([[1, 2, 3], [4, 5, 6]])
        result = validator.validate(arr, "matrix").has_shape((None, 3)).get()
        assert result.shape == (2, 3)
    
    def test_has_shape_fails(self):
        validator = InputValidator()
        arr = np.array([1, 2, 3])
        with pytest.raises(DataShapeError, match="wrong number of dimensions"):
            validator.validate(arr, "arr").has_shape((3, 1))
    
    def test_has_min_size(self):
        validator = InputValidator()
        arr = np.array([1, 2, 3, 4, 5])
        result = validator.validate(arr, "arr").has_min_size(3).get()
        assert len(result) == 5
    
    def test_has_min_size_fails(self):
        validator = InputValidator()
        arr = np.array([1, 2])
        with pytest.raises(DataShapeError, match="insufficient size"):
            validator.validate(arr, "arr").has_min_size(5)
    
    def test_in_range(self):
        validator = InputValidator()
        result = validator.validate(5.0, "value").in_range(0.0, 10.0).get()
        assert result == 5.0
    
    def test_in_range_array(self):
        validator = InputValidator()
        arr = np.array([0.1, 0.5, 0.9])
        result = validator.validate(arr, "probs").in_range(0.0, 1.0).get()
        assert np.all(result >= 0.0) and np.all(result <= 1.0)
    
    def test_in_range_fails(self):
        validator = InputValidator()
        arr = np.array([0.1, 1.5, 0.9])
        with pytest.raises(DataRangeError, match="outside"):
            validator.validate(arr, "probs").in_range(0.0, 1.0)
    
    def test_is_positive(self):
        validator = InputValidator()
        result = validator.validate(1.5, "value").is_positive().get()
        assert result == 1.5
    
    def test_is_positive_array(self):
        validator = InputValidator()
        arr = np.array([1, 2, 3])
        result = validator.validate(arr, "arr").is_positive().get()
        assert np.all(result > 0)
    
    def test_is_finite(self):
        validator = InputValidator()
        result = validator.validate(1.5, "value").is_finite().get()
        assert result == 1.5
    
    def test_is_finite_fails_nan(self):
        validator = InputValidator()
        with pytest.raises(InvalidInputError, match="not finite"):
            validator.validate(np.nan, "value").is_finite()
    
    def test_is_finite_fails_inf(self):
        validator = InputValidator()
        with pytest.raises(InvalidInputError, match="not finite"):
            validator.validate(np.inf, "value").is_finite()
    
    def test_is_finite_array_with_nan(self):
        validator = InputValidator()
        arr = np.array([1.0, np.nan, 3.0])
        with pytest.raises(InvalidInputError, match="NaN or Inf"):
            validator.validate(arr, "arr").is_finite()
    
    def test_is_in(self):
        validator = InputValidator()
        result = validator.validate("linear", "type").is_in(["linear", "cyclic"]).get()
        assert result == "linear"
    
    def test_is_in_fails(self):
        validator = InputValidator()
        with pytest.raises(InvalidInputError, match="must be one of"):
            validator.validate("unknown", "type").is_in(["linear", "cyclic"])
    
    def test_custom_predicate(self):
        validator = InputValidator()
        result = validator.validate(10, "value") \
            .custom(lambda x: x % 2 == 0, "must be even") \
            .get()
        assert result == 10
    
    def test_custom_predicate_fails(self):
        validator = InputValidator()
        with pytest.raises(InvalidInputError, match="must be even"):
            validator.validate(11, "value").custom(lambda x: x % 2 == 0, "must be even")
    
    def test_chaining_multiple_validations(self):
        validator = InputValidator()
        arr = np.array([[0.1, 0.2], [0.3, 0.4]])
        result = validator.validate(arr, "matrix") \
            .not_none() \
            .is_numpy_array() \
            .has_shape((2, 2)) \
            .in_range(0.0, 1.0) \
            .is_finite() \
            .get()
        assert result.shape == (2, 2)


class TestConvenienceValidators:
    """Test high-level convenience validators."""
    
    def test_validate_states_array(self):
        states = [[1.0, 2.0], [3.0, 4.0]]
        result = validate_states_array(states, state_dim=2)
        assert result.shape == (2, 2)
    
    def test_validate_states_array_fails_shape(self):
        states = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        with pytest.raises(DataShapeError):
            validate_states_array(states, state_dim=2)
    
    def test_validate_probability_distribution(self):
        probs = np.array([0.2, 0.3, 0.5])
        result = validate_probability_distribution(probs)
        assert np.allclose(np.sum(result), 1.0)
    
    def test_validate_probability_distribution_fails_range(self):
        probs = np.array([0.5, 0.7, -0.2])
        with pytest.raises(DataRangeError):
            validate_probability_distribution(probs)
    
    def test_validate_probability_distribution_fails_sum(self):
        probs = np.array([0.2, 0.3, 0.3])  # sums to 0.8
        with pytest.raises(DataRangeError, match="must sum to 1.0"):
            validate_probability_distribution(probs)
    
    def test_validate_trajectory_type(self):
        result = validate_trajectory_type("linear")
        assert result == "linear"
    
    def test_validate_trajectory_type_fails(self):
        with pytest.raises(InvalidInputError):
            validate_trajectory_type("unknown")
    
    def test_validate_window_size(self):
        result = validate_window_size(10)
        assert result == 10
    
    def test_validate_window_size_fails_too_small(self):
        with pytest.raises(InvalidInputError):
            validate_window_size(1)


class TestOrchestratorErrorHandling:
    """Test error handling in orchestrator."""
    
    def test_unknown_archetype_raises_error(self):
        with pytest.raises(ConfigurationError, match="Unknown archetype"):
            AlignmentDynamicsOrchestrator("NONEXISTENT_ARCHETYPE")
    
    def test_invalid_epsilon_raises_error(self):
        with pytest.raises(ConfigurationError):
            AlignmentDynamicsOrchestrator(
                "HIGH_DRIFT_HIGH_DIVERGENCE",
                observation_parameters={"epsilon_stability": -1.0}
            )
    
    def test_invalid_stimulus_levels_raises_error(self):
        with pytest.raises(DataRangeError):
            AlignmentDynamicsOrchestrator(
                "HIGH_DRIFT_HIGH_DIVERGENCE",
                stimulus_levels=[0.5, np.nan, 1.0]
            )
    
    def test_mismatched_state_shapes_raises_error(self):
        orchestrator = AlignmentDynamicsOrchestrator("HIGH_DRIFT_HIGH_DIVERGENCE")
        target = np.array([1.0, 1.0])
        states = [np.array([0.0, 0.0]), np.array([1.0, 1.0, 1.0])]  # wrong shape
        
        with pytest.raises(InvalidInputError, match="shape doesn't match"):
            orchestrator.run_observation_cycle(target, states, dt=0.1)
    
    def test_non_finite_state_raises_error(self):
        orchestrator = AlignmentDynamicsOrchestrator("HIGH_DRIFT_HIGH_DIVERGENCE")
        target = np.array([1.0, 1.0])
        states = [np.array([0.0, 0.0]), np.array([np.nan, 1.0])]
        
        with pytest.raises(InvalidInputError, match="non-finite"):
            orchestrator.run_observation_cycle(target, states, dt=0.1)
    
    def test_empty_states_raises_error(self):
        orchestrator = AlignmentDynamicsOrchestrator("HIGH_DRIFT_HIGH_DIVERGENCE")
        target = np.array([1.0, 1.0])
        states = []
        
        with pytest.raises(InvalidInputError, match="at least one state"):
            orchestrator.run_observation_cycle(target, states, dt=0.1)
    
    def test_invalid_dt_raises_error(self):
        orchestrator = AlignmentDynamicsOrchestrator("HIGH_DRIFT_HIGH_DIVERGENCE")
        target = np.array([1.0, 1.0])
        states = [np.array([0.0, 0.0]), np.array([1.0, 1.0])]
        
        with pytest.raises(DataRangeError, match="must be positive"):
            orchestrator.run_observation_cycle(target, states, dt=-0.1)


class TestTrajectoryErrorHandling:
    """Test error handling in trajectory generation."""
    
    def test_invalid_count_raises_error(self):
        with pytest.raises(InvalidInputError):
            build_trajectory(count=1)
    
    def test_invalid_trajectory_type_raises_error(self):
        with pytest.raises(InvalidInputError):
            build_trajectory(trajectory_type="unknown")
    
    def test_negative_noise_raises_error(self):
        with pytest.raises(InvalidInputError):
            build_trajectory(noise_level=-0.1)


class TestWeightParsingErrors:
    """Test error handling in weight parsing."""
    
    def test_invalid_format_raises_error(self):
        with pytest.raises(ConfigurationError, match="Invalid weight override"):
            parse_weights(["autonomy:0.5"])  # wrong separator
    
    def test_unknown_metric_raises_error(self):
        with pytest.raises(ConfigurationError, match="Unknown metric"):
            parse_weights(["unknown=0.5"])
    
    def test_invalid_value_raises_error(self):
        with pytest.raises(ConfigurationError):
            parse_weights(["autonomy=abc"])
    
    def test_negative_weight_raises_error(self):
        with pytest.raises(DataRangeError):
            parse_weights(["autonomy=-0.5"])
    
    def test_inf_weight_raises_error(self):
        with pytest.raises(DataRangeError):
            parse_weights(["autonomy=inf"])
