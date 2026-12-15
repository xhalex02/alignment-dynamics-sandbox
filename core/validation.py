"""
Input validation utilities for Alignment Dynamics Sandbox.

Provides reusable validators for common input patterns.
"""

import numpy as np
from typing import Any, List, Optional, Union, Callable
from core.exceptions import (
    InvalidInputError,
    DataShapeError,
    DataRangeError,
    validate_not_none,
    validate_positive,
    validate_range as _validate_range
)


class InputValidator:
    """
    Centralized input validation with fluent API.
    
    Usage:
        validator = InputValidator()
        states = validator.validate(states_input, "states") \
            .not_none() \
            .is_numpy_array() \
            .has_shape((None, 10)) \
            .in_range(0.0, 1.0) \
            .get()
    """
    
    def __init__(self):
        self.value: Any = None
        self.name: str = ""
    
    def validate(self, value: Any, name: str) -> 'InputValidator':
        """
        Start validation chain.
        
        Args:
            value: Value to validate
            name: Name for error messages
            
        Returns:
            Self for chaining
        """
        self.value = value
        self.name = name
        return self
    
    def not_none(self) -> 'InputValidator':
        """Validate value is not None."""
        validate_not_none(self.value, self.name)
        return self
    
    def is_type(self, expected_type: type) -> 'InputValidator':
        """
        Validate value is of expected type.
        
        Args:
            expected_type: Expected type
            
        Returns:
            Self for chaining
            
        Raises:
            InvalidInputError: If type doesn't match
        """
        if not isinstance(self.value, expected_type):
            raise InvalidInputError(
                f"{self.name} must be of type {expected_type.__name__}",
                details={
                    "parameter": self.name,
                    "expected_type": expected_type.__name__,
                    "actual_type": type(self.value).__name__
                }
            )
        return self
    
    def is_numpy_array(self) -> 'InputValidator':
        """
        Validate value is numpy array (or convert to it).
        
        Returns:
            Self for chaining
        """
        try:
            self.value = np.asarray(self.value)
        except (ValueError, TypeError) as e:
            raise InvalidInputError(
                f"{self.name} cannot be converted to numpy array",
                details={"parameter": self.name, "error": str(e)}
            )
        return self
    
    def has_shape(self, expected_shape: tuple) -> 'InputValidator':
        """
        Validate array shape (None for any size in that dimension).
        
        Args:
            expected_shape: Expected shape tuple
            
        Returns:
            Self for chaining
            
        Raises:
            DataShapeError: If shape doesn't match
        """
        if not isinstance(self.value, np.ndarray):
            raise DataShapeError(
                f"{self.name} must be numpy array for shape validation",
                details={"parameter": self.name}
            )
        
        actual_shape = self.value.shape
        
        # Check dimension count
        if len(actual_shape) != len(expected_shape):
            raise DataShapeError(
                f"{self.name} has wrong number of dimensions",
                details={
                    "parameter": self.name,
                    "expected_dims": len(expected_shape),
                    "actual_dims": len(actual_shape),
                    "actual_shape": actual_shape
                }
            )
        
        # Check each dimension
        for i, (actual, expected) in enumerate(zip(actual_shape, expected_shape)):
            if expected is not None and actual != expected:
                raise DataShapeError(
                    f"{self.name} dimension {i} has wrong size",
                    details={
                        "parameter": self.name,
                        "dimension": i,
                        "expected_size": expected,
                        "actual_size": actual,
                        "expected_shape": expected_shape,
                        "actual_shape": actual_shape
                    }
                )
        
        return self
    
    def has_min_size(self, min_size: int, axis: int = 0) -> 'InputValidator':
        """
        Validate array has minimum size along axis.
        
        Args:
            min_size: Minimum required size
            axis: Axis to check
            
        Returns:
            Self for chaining
            
        Raises:
            DataShapeError: If size too small
        """
        if not isinstance(self.value, np.ndarray):
            raise DataShapeError(
                f"{self.name} must be numpy array",
                details={"parameter": self.name}
            )
        
        actual_size = self.value.shape[axis] if axis < len(self.value.shape) else 0
        
        if actual_size < min_size:
            raise DataShapeError(
                f"{self.name} has insufficient size on axis {axis}",
                details={
                    "parameter": self.name,
                    "axis": axis,
                    "min_size": min_size,
                    "actual_size": actual_size
                }
            )
        
        return self
    
    def in_range(self, min_val: float, max_val: float) -> 'InputValidator':
        """
        Validate all values in array are within range.
        
        Args:
            min_val: Minimum value (inclusive)
            max_val: Maximum value (inclusive)
            
        Returns:
            Self for chaining
            
        Raises:
            DataRangeError: If any value out of range
        """
        if isinstance(self.value, np.ndarray):
            if np.any(self.value < min_val) or np.any(self.value > max_val):
                raise DataRangeError(
                    f"{self.name} contains values outside [{min_val}, {max_val}]",
                    details={
                        "parameter": self.name,
                        "min": min_val,
                        "max": max_val,
                        "actual_min": float(np.min(self.value)),
                        "actual_max": float(np.max(self.value))
                    }
                )
        else:
            _validate_range(self.value, min_val, max_val, self.name)
        
        return self
    
    def is_positive(self) -> 'InputValidator':
        """
        Validate value(s) are positive.
        
        Returns:
            Self for chaining
            
        Raises:
            DataRangeError: If not positive
        """
        if isinstance(self.value, np.ndarray):
            if np.any(self.value <= 0):
                raise DataRangeError(
                    f"{self.name} must contain only positive values",
                    details={
                        "parameter": self.name,
                        "min_value": float(np.min(self.value))
                    }
                )
        else:
            validate_positive(self.value, self.name)
        
        return self
    
    def is_finite(self) -> 'InputValidator':
        """
        Validate all values are finite (no NaN or Inf).
        
        Returns:
            Self for chaining
            
        Raises:
            InvalidInputError: If contains NaN or Inf
        """
        if isinstance(self.value, np.ndarray):
            if not np.all(np.isfinite(self.value)):
                raise InvalidInputError(
                    f"{self.name} contains NaN or Inf values",
                    details={
                        "parameter": self.name,
                        "has_nan": bool(np.any(np.isnan(self.value))),
                        "has_inf": bool(np.any(np.isinf(self.value)))
                    }
                )
        elif isinstance(self.value, (int, float)):
            if not np.isfinite(self.value):
                raise InvalidInputError(
                    f"{self.name} is not finite",
                    details={"parameter": self.name, "value": self.value}
                )
        
        return self
    
    def is_in(self, valid_values: List[Any]) -> 'InputValidator':
        """
        Validate value is in list of valid values.
        
        Args:
            valid_values: List of acceptable values
            
        Returns:
            Self for chaining
            
        Raises:
            InvalidInputError: If not in valid values
        """
        if self.value not in valid_values:
            raise InvalidInputError(
                f"{self.name} must be one of {valid_values}",
                details={
                    "parameter": self.name,
                    "value": self.value,
                    "valid_values": valid_values
                }
            )
        
        return self
    
    def custom(self, predicate: Callable[[Any], bool], error_message: str) -> 'InputValidator':
        """
        Apply custom validation predicate.
        
        Args:
            predicate: Function that returns True if valid
            error_message: Error message if predicate fails
            
        Returns:
            Self for chaining
            
        Raises:
            InvalidInputError: If predicate returns False
        """
        if not predicate(self.value):
            raise InvalidInputError(
                f"{self.name}: {error_message}",
                details={"parameter": self.name}
            )
        
        return self
    
    def get(self) -> Any:
        """
        Get validated value.
        
        Returns:
            The validated value
        """
        return self.value


# Convenience validators for common patterns
def validate_states_array(states: Any, name: str = "states", state_dim: Optional[int] = None) -> np.ndarray:
    """
    Validate states array.
    
    Args:
        states: States to validate
        name: Parameter name
        state_dim: Expected state dimension (None for any)
        
    Returns:
        Validated numpy array
        
    Raises:
        DataShapeError, InvalidInputError: If validation fails
    """
    validator = InputValidator()
    validator.validate(states, name) \
        .not_none() \
        .is_numpy_array() \
        .has_shape((None, state_dim)) \
        .is_finite()
    
    return validator.get()


def validate_probability_distribution(probs: Any, name: str = "probabilities") -> np.ndarray:
    """
    Validate probability distribution.
    
    Args:
        probs: Probabilities to validate
        name: Parameter name
        
    Returns:
        Validated numpy array
        
    Raises:
        DataRangeError, InvalidInputError: If not valid distribution
    """
    validator = InputValidator()
    probs = validator.validate(probs, name) \
        .not_none() \
        .is_numpy_array() \
        .in_range(0.0, 1.0) \
        .is_finite() \
        .get()
    
    # Check sums to 1 (within tolerance)
    prob_sum = np.sum(probs, axis=-1)
    if not np.allclose(prob_sum, 1.0, rtol=1e-5):
        raise DataRangeError(
            f"{name} must sum to 1.0",
            details={
                "parameter": name,
                "sum": float(np.mean(prob_sum)),
                "expected": 1.0
            }
        )
    
    return probs


def validate_trajectory_type(trajectory_type: str) -> str:
    """
    Validate trajectory type.
    
    Args:
        trajectory_type: Type to validate
        
    Returns:
        Validated type
        
    Raises:
        InvalidInputError: If invalid type
    """
    valid_types = ["linear", "random_walk", "sinusoidal", "drift"]
    
    validator = InputValidator()
    return validator.validate(trajectory_type, "trajectory_type") \
        .not_none() \
        .is_in(valid_types) \
        .get()


def validate_window_size(window_size: int, min_size: int = 2) -> int:
    """
    Validate window size parameter.
    
    Args:
        window_size: Window size to validate
        min_size: Minimum allowed size
        
    Returns:
        Validated window size
        
    Raises:
        InvalidInputError, DataRangeError: If invalid
    """
    validator = InputValidator()
    return validator.validate(window_size, "window_size") \
        .not_none() \
        .is_type(int) \
        .custom(lambda x: x >= min_size, f"must be >= {min_size}") \
        .get()
