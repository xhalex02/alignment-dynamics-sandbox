"""
Custom exceptions for Alignment Dynamics Sandbox.

Provides domain-specific exceptions for better error handling and debugging.
"""

from typing import Optional, Any


class AlignmentDynamicsError(Exception):
    """Base exception for all alignment dynamics errors."""
    
    def __init__(self, message: str, details: Optional[dict] = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}
    
    def __str__(self):
        if self.details:
            details_str = ", ".join(f"{k}={v}" for k, v in self.details.items())
            return f"{self.message} ({details_str})"
        return self.message


# Configuration & Initialization Errors
class ConfigurationError(AlignmentDynamicsError):
    """Raised when configuration is invalid or missing."""
    pass


class InitializationError(AlignmentDynamicsError):
    """Raised when component initialization fails."""
    pass


# Data & Validation Errors
class InvalidInputError(AlignmentDynamicsError):
    """Raised when input data is invalid."""
    pass


class DataShapeError(InvalidInputError):
    """Raised when data has unexpected shape or dimensions."""
    pass


class DataRangeError(InvalidInputError):
    """Raised when data values are out of expected range."""
    pass


# State & Buffer Errors
class StateError(AlignmentDynamicsError):
    """Raised when state management operations fail."""
    pass


class BufferEmptyError(StateError):
    """Raised when attempting to access empty buffer."""
    pass


class BufferOverflowError(StateError):
    """Raised when buffer capacity is exceeded."""
    pass


class InsufficientDataError(StateError):
    """Raised when insufficient data for computation."""
    pass


# Model & Adapter Errors
class ModelError(AlignmentDynamicsError):
    """Base exception for model-related errors."""
    pass


class ModelNotLoadedError(ModelError):
    """Raised when model is not properly loaded."""
    pass


class InferenceError(ModelError):
    """Raised when model inference fails."""
    pass


class AdapterError(ModelError):
    """Raised when model adapter encounters an error."""
    pass


# Metric & Analysis Errors
class MetricError(AlignmentDynamicsError):
    """Base exception for metric computation errors."""
    pass


class MetricComputationError(MetricError):
    """Raised when metric calculation fails."""
    pass


class ConvergenceError(MetricError):
    """Raised when iterative metric computation doesn't converge."""
    pass


# Observer Errors
class ObserverError(AlignmentDynamicsError):
    """Base exception for observer-related errors."""
    pass


class ObserverNotFoundError(ObserverError):
    """Raised when requested observer is not registered."""
    pass


class ObservationError(ObserverError):
    """Raised when observation process fails."""
    pass


# Factory & Dependency Injection Errors
class FactoryError(AlignmentDynamicsError):
    """Raised when factory instantiation fails."""
    pass


class DependencyError(AlignmentDynamicsError):
    """Raised when dependency injection fails."""
    pass


# File & I/O Errors
class FileOperationError(AlignmentDynamicsError):
    """Raised when file operations fail."""
    pass


class SerializationError(AlignmentDynamicsError):
    """Raised when serialization/deserialization fails."""
    pass


# Utility Functions
def validate_not_none(value: Any, name: str) -> Any:
    """
    Validate that a value is not None.
    
    Args:
        value: Value to check
        name: Name of the value for error message
        
    Returns:
        The value if not None
        
    Raises:
        InvalidInputError: If value is None
    """
    if value is None:
        raise InvalidInputError(
            f"{name} cannot be None",
            details={"parameter": name}
        )
    return value


def validate_positive(value: float, name: str) -> float:
    """
    Validate that a numeric value is positive.
    
    Args:
        value: Value to check
        name: Name of the value for error message
        
    Returns:
        The value if positive
        
    Raises:
        DataRangeError: If value is not positive
    """
    if value <= 0:
        raise DataRangeError(
            f"{name} must be positive",
            details={"parameter": name, "value": value}
        )
    return value


def validate_range(value: float, min_val: float, max_val: float, name: str) -> float:
    """
    Validate that a value is within a specific range.
    
    Args:
        value: Value to check
        min_val: Minimum allowed value (inclusive)
        max_val: Maximum allowed value (inclusive)
        name: Name of the value for error message
        
    Returns:
        The value if in range
        
    Raises:
        DataRangeError: If value is out of range
    """
    if not (min_val <= value <= max_val):
        raise DataRangeError(
            f"{name} must be between {min_val} and {max_val}",
            details={
                "parameter": name,
                "value": value,
                "min": min_val,
                "max": max_val
            }
        )
    return value


def validate_array_shape(array, expected_shape: tuple, name: str):
    """
    Validate that an array has the expected shape.
    
    Args:
        array: Array to check (numpy array or list)
        expected_shape: Expected shape tuple (None for any size)
        name: Name of the array for error message
        
    Raises:
        DataShapeError: If shape doesn't match
    """
    import numpy as np
    
    arr = np.asarray(array)
    actual_shape = arr.shape
    
    # Check dimension count
    if len(actual_shape) != len(expected_shape):
        raise DataShapeError(
            f"{name} has wrong number of dimensions",
            details={
                "parameter": name,
                "expected_dims": len(expected_shape),
                "actual_dims": len(actual_shape),
                "actual_shape": actual_shape
            }
        )
    
    # Check each dimension (None means any size)
    for i, (actual, expected) in enumerate(zip(actual_shape, expected_shape)):
        if expected is not None and actual != expected:
            raise DataShapeError(
                f"{name} dimension {i} has wrong size",
                details={
                    "parameter": name,
                    "dimension": i,
                    "expected_size": expected,
                    "actual_size": actual,
                    "actual_shape": actual_shape
                }
            )
