"""
Centralized logging configuration for Alignment Dynamics Sandbox.

Provides structured logging with different levels and output formats.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


class AlignmentLogger:
    """
    Centralized logger for the alignment dynamics system.
    
    Features:
    - Structured logging with consistent format
    - File and console output
    - Different log levels for components
    - Rotating log files
    """
    
    _instances = {}
    _log_dir: Optional[Path] = None
    _file_handler: Optional[logging.FileHandler] = None
    _console_handler: Optional[logging.StreamHandler] = None
    
    @classmethod
    def configure(cls, 
                  log_dir: Optional[str] = None,
                  level: str = "INFO",
                  console: bool = True,
                  file: bool = True):
        """
        Configure global logging settings.
        
        Args:
            log_dir: Directory for log files (default: ./logs)
            level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            console: Whether to log to console
            file: Whether to log to file
        """
        if log_dir:
            cls._log_dir = Path(log_dir)
        else:
            cls._log_dir = Path("logs")
        
        cls._log_dir.mkdir(exist_ok=True)
        
        # Create file handler
        if file:
            log_file = cls._log_dir / f"alignment_dynamics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
            cls._file_handler = logging.FileHandler(log_file, encoding='utf-8')
            cls._file_handler.setLevel(getattr(logging, level))
            file_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            cls._file_handler.setFormatter(file_formatter)
        
        # Create console handler
        if console:
            cls._console_handler = logging.StreamHandler(sys.stdout)
            cls._console_handler.setLevel(getattr(logging, level))
            console_formatter = logging.Formatter(
                '%(levelname)s - %(name)s - %(message)s'
            )
            cls._console_handler.setFormatter(console_formatter)
    
    @classmethod
    def get_logger(cls, name: str) -> logging.Logger:
        """
        Get or create a logger for a specific component.
        
        Args:
            name: Logger name (usually module name)
            
        Returns:
            Configured logger instance
        """
        if name in cls._instances:
            return cls._instances[name]
        
        # Ensure logging is configured
        if cls._file_handler is None and cls._console_handler is None:
            cls.configure()
        
        logger = logging.getLogger(name)
        logger.setLevel(logging.DEBUG)  # Let handlers control actual level
        
        # Remove existing handlers to avoid duplicates
        logger.handlers.clear()
        
        # Add configured handlers
        if cls._file_handler:
            logger.addHandler(cls._file_handler)
        if cls._console_handler:
            logger.addHandler(cls._console_handler)
        
        # Prevent propagation to root logger
        logger.propagate = False
        
        cls._instances[name] = logger
        return logger


# Convenience functions
def get_logger(name: str) -> logging.Logger:
    """
    Get a logger for a component.
    
    Args:
        name: Component name
        
    Returns:
        Logger instance
    """
    return AlignmentLogger.get_logger(name)


def configure_logging(log_dir: Optional[str] = None,
                     level: str = "INFO",
                     console: bool = True,
                     file: bool = True):
    """
    Configure global logging.
    
    Args:
        log_dir: Directory for log files
        level: Logging level
        console: Whether to log to console
        file: Whether to log to file
    """
    AlignmentLogger.configure(log_dir=log_dir, level=level, console=console, file=file)


# Component-specific loggers
def get_orchestrator_logger() -> logging.Logger:
    """Get logger for orchestrator component."""
    return get_logger("orchestrator")


def get_observer_logger(observer_name: str) -> logging.Logger:
    """Get logger for a specific observer."""
    return get_logger(f"observer.{observer_name}")


def get_metrics_logger(metric_name: str) -> logging.Logger:
    """Get logger for a specific metric."""
    return get_logger(f"metrics.{metric_name}")


def get_model_logger(model_name: str) -> logging.Logger:
    """Get logger for a specific model adapter."""
    return get_logger(f"model.{model_name}")


def get_state_logger() -> logging.Logger:
    """Get logger for state management."""
    return get_logger("state")


# Context manager for temporary log level changes
class TemporaryLogLevel:
    """
    Context manager to temporarily change log level.
    
    Usage:
        with TemporaryLogLevel("DEBUG"):
            # Code here will have DEBUG level logging
            ...
    """
    
    def __init__(self, level: str, logger_name: Optional[str] = None):
        self.level = level
        self.logger_name = logger_name
        self.original_level = None
        self.logger = None
    
    def __enter__(self):
        if self.logger_name:
            self.logger = get_logger(self.logger_name)
        else:
            self.logger = logging.getLogger()
        
        self.original_level = self.logger.level
        self.logger.setLevel(getattr(logging, self.level))
        return self.logger
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.logger:
            self.logger.setLevel(self.original_level)


# Performance logging decorator
def log_performance(logger: Optional[logging.Logger] = None):
    """
    Decorator to log function execution time.
    
    Args:
        logger: Logger to use (creates default if None)
        
    Usage:
        @log_performance()
        def my_function():
            ...
    """
    import functools
    import time
    
    def decorator(func):
        nonlocal logger
        if logger is None:
            logger = get_logger(func.__module__)
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                elapsed = time.time() - start_time
                logger.debug(
                    f"{func.__name__} completed in {elapsed:.3f}s"
                )
                return result
            except Exception as e:
                elapsed = time.time() - start_time
                logger.error(
                    f"{func.__name__} failed after {elapsed:.3f}s: {e}"
                )
                raise
        
        return wrapper
    return decorator
