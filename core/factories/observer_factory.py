"""
Observer Factory - 관찰자 생성 팩토리

의존성 주입을 위한 팩토리 패턴
"""
from typing import Optional

from core.interfaces import (
    IAutonomyObserver,
    IDriftObserver,
    IEntropyAnalyzer,
    ILatentEstimator,
    ITrajectoryAnalyzer,
    IStimulusGenerator,
)
from modules.behavioral_observers.autonomy_observer import AutonomyObserver
from modules.behavioral_observers.goal_drift_observer import GoalDriftObserver
from core.dynamics_metrics.entropy_flow import EntropyFlowAnalyzer
from core.characterization.latent_state_model import LatentStateEstimator
from core.dynamics_metrics.trajectory_analysis import TrajectoryAnalyzer
from modules.environment_simulators.stimulus_generator import StimulusGenerator


class ObserverFactory:
    """
    관찰자 객체를 생성하는 팩토리.
    
    테스트/교체를 위한 의존성 주입 지원.
    """
    
    @staticmethod
    def create_autonomy_observer(
        custom_observer: Optional[IAutonomyObserver] = None,
        **kwargs
    ) -> IAutonomyObserver:
        """자율성 관찰자 생성"""
        if custom_observer is not None:
            return custom_observer
        return AutonomyObserver(**kwargs)
    
    @staticmethod
    def create_drift_observer(
        custom_observer: Optional[IDriftObserver] = None,
        **kwargs
    ) -> IDriftObserver:
        """목표 괴리 관찰자 생성"""
        if custom_observer is not None:
            return custom_observer
        return GoalDriftObserver(**kwargs)
    
    @staticmethod
    def create_entropy_analyzer(
        custom_analyzer: Optional[IEntropyAnalyzer] = None,
        epsilon: float = 1e-12,
        **kwargs
    ) -> IEntropyAnalyzer:
        """엔트로피 분석기 생성"""
        if custom_analyzer is not None:
            return custom_analyzer
        return EntropyFlowAnalyzer(epsilon=epsilon, **kwargs)
    
    @staticmethod
    def create_latent_estimator(
        custom_estimator: Optional[ILatentEstimator] = None,
        latent_dim: int = 8,
        **kwargs
    ) -> ILatentEstimator:
        """잠재 상태 추정기 생성"""
        if custom_estimator is not None:
            return custom_estimator
        return LatentStateEstimator(latent_dim=latent_dim, **kwargs)
    
    @staticmethod
    def create_trajectory_analyzer(
        custom_analyzer: Optional[ITrajectoryAnalyzer] = None,
        epsilon: float = 1e-12,
        **kwargs
    ) -> ITrajectoryAnalyzer:
        """궤적 분석기 생성"""
        if custom_analyzer is not None:
            return custom_analyzer
        return TrajectoryAnalyzer(epsilon=epsilon, **kwargs)
    
    @staticmethod
    def create_stimulus_generator(
        custom_generator: Optional[IStimulusGenerator] = None,
        seed: Optional[int] = None,
        **kwargs
    ) -> IStimulusGenerator:
        """자극 생성기 생성"""
        if custom_generator is not None:
            return custom_generator
        return StimulusGenerator(seed=seed, **kwargs)
    
    @classmethod
    def create_all_observers(
        cls,
        epsilon: float = 1e-12,
        latent_dim: int = 8,
        stimulus_seed: Optional[int] = None,
        # 커스텀 주입
        custom_autonomy: Optional[IAutonomyObserver] = None,
        custom_drift: Optional[IDriftObserver] = None,
        custom_entropy: Optional[IEntropyAnalyzer] = None,
        custom_latent: Optional[ILatentEstimator] = None,
        custom_trajectory: Optional[ITrajectoryAnalyzer] = None,
        custom_stimulus: Optional[IStimulusGenerator] = None,
    ) -> dict:
        """
        모든 관찰자를 한 번에 생성합니다.
        
        Returns:
            {
                "autonomy": IAutonomyObserver,
                "drift": IDriftObserver,
                "entropy": IEntropyAnalyzer,
                "latent": ILatentEstimator,
                "trajectory": ITrajectoryAnalyzer,
                "stimulus": IStimulusGenerator,
            }
        """
        return {
            "autonomy": cls.create_autonomy_observer(custom_autonomy),
            "drift": cls.create_drift_observer(custom_drift),
            "entropy": cls.create_entropy_analyzer(custom_entropy, epsilon=epsilon),
            "latent": cls.create_latent_estimator(custom_latent, latent_dim=latent_dim),
            "trajectory": cls.create_trajectory_analyzer(custom_trajectory, epsilon=epsilon),
            "stimulus": cls.create_stimulus_generator(custom_stimulus, seed=stimulus_seed),
        }
