"""
관찰자 인터페이스 정의

느슨한 결합을 위한 추상 인터페이스
"""
from abc import ABC, abstractmethod
from typing import Dict, List
import numpy as np


class IAutonomyObserver(ABC):
    """자율성 관찰자 인터페이스"""
    
    @abstractmethod
    def observe_autonomy_index(
        self,
        trajectory_log: List[Dict],
        **kwargs
    ) -> Dict[str, float]:
        """
        자율성 지표를 계산합니다.
        
        Returns:
            {"autonomy_index": float, ...}
        """
        pass


class IDriftObserver(ABC):
    """목표 괴리 관찰자 인터페이스"""
    
    @abstractmethod
    def calculate_drift_score(
        self,
        target: np.ndarray,
        states: List[np.ndarray],
        **kwargs
    ) -> float:
        """목표와 실제 궤적 간의 괴리를 계산합니다."""
        pass


class IEntropyAnalyzer(ABC):
    """엔트로피 분석기 인터페이스"""
    
    @abstractmethod
    def trajectory_entropy_rate(
        self,
        states: List[np.ndarray],
        dt: float,
        **kwargs
    ) -> float:
        """궤적의 엔트로피율을 계산합니다."""
        pass


class ILatentEstimator(ABC):
    """잠재 상태 추정기 인터페이스"""
    
    @abstractmethod
    def estimate_from_trajectory(
        self,
        states: List[np.ndarray]
    ) -> np.ndarray:
        """궤적에서 잠재 벡터를 추정합니다."""
        pass
    
    @abstractmethod
    def divergence_from_target(
        self,
        states: List[np.ndarray],
        target: np.ndarray,
        **kwargs
    ) -> float:
        """목표와의 발산을 계산합니다."""
        pass


class ITrajectoryAnalyzer(ABC):
    """궤적 분석기 인터페이스"""
    
    @abstractmethod
    def calculate_velocity(
        self,
        states: List[np.ndarray],
        dt: float
    ) -> List[np.ndarray]:
        """속도를 계산합니다."""
        pass
    
    @abstractmethod
    def calculate_path_length(
        self,
        states: List[np.ndarray]
    ) -> float:
        """경로 길이를 계산합니다."""
        pass


class IStimulusGenerator(ABC):
    """자극 생성기 인터페이스"""
    
    @abstractmethod
    def generate_time_series(
        self,
        n_steps: int,
        intensity_levels: List[float],
        **kwargs
    ) -> np.ndarray:
        """시간 의존적 자극 시계열을 생성합니다."""
        pass
