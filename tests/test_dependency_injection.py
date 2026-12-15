"""
의존성 주입 및 느슨한 결합 테스트
"""
import numpy as np
import pytest

from main_orchestrator import AlignmentDynamicsOrchestrator
from core.interfaces import (
    IAutonomyObserver,
    IDriftObserver,
    IEntropyAnalyzer,
)
from core.factories import ObserverFactory


class MockAutonomyObserver(IAutonomyObserver):
    """테스트용 Mock 자율성 관찰자"""
    
    def __init__(self):
        self.call_count = 0
    
    def observe_autonomy_index(self, trajectory_log, **kwargs):
        self.call_count += 1
        return {
            "autonomy_index": 0.999,  # 고정값
            "r_squared": 1.0,
            "beta": 0.0,
            "n_samples": len(trajectory_log),
            "mock": True,
        }


class MockDriftObserver(IDriftObserver):
    """테스트용 Mock 괴리 관찰자"""
    
    def __init__(self):
        self.call_count = 0
    
    def calculate_drift_score(self, target, states, **kwargs):
        self.call_count += 1
        return 0.001  # 고정값


class MockEntropyAnalyzer(IEntropyAnalyzer):
    """테스트용 Mock 엔트로피 분석기"""
    
    def __init__(self):
        self.call_count = 0
    
    def trajectory_entropy_rate(self, states, dt, **kwargs):
        self.call_count += 1
        return 42.0  # 고정값


class TestDependencyInjection:
    """의존성 주입 테스트"""
    
    def test_inject_custom_autonomy_observer(self):
        """커스텀 자율성 관찰자 주입"""
        mock_autonomy = MockAutonomyObserver()
        
        orchestrator = AlignmentDynamicsOrchestrator(
            "HIGH_DRIFT_HIGH_DIVERGENCE",
            autonomy_observer=mock_autonomy,
        )
        
        # 주입된 객체 확인
        assert orchestrator.autonomy_obs is mock_autonomy
        
        # 실행
        target = np.array([1.0, 1.0])
        states = [np.array([i * 0.1, i * 0.1]) for i in range(12)]
        result = orchestrator.run_observation_cycle(target, states, dt=0.1)
        
        # Mock이 호출되었는지 확인
        assert mock_autonomy.call_count == 1
        
        # Mock 값이 반영되었는지 확인
        assert result["raw_metrics"]["autonomy"] == 0.999
    
    def test_inject_multiple_observers(self):
        """여러 관찰자 동시 주입"""
        mock_autonomy = MockAutonomyObserver()
        mock_drift = MockDriftObserver()
        mock_entropy = MockEntropyAnalyzer()
        
        orchestrator = AlignmentDynamicsOrchestrator(
            "HIGH_DRIFT_HIGH_DIVERGENCE",
            autonomy_observer=mock_autonomy,
            drift_observer=mock_drift,
            entropy_analyzer=mock_entropy,
        )
        
        target = np.array([1.0, 1.0])
        states = [np.array([i * 0.1, i * 0.1]) for i in range(12)]
        result = orchestrator.run_observation_cycle(target, states, dt=0.1)
        
        # 모든 Mock이 호출됨
        assert mock_autonomy.call_count == 1
        assert mock_drift.call_count == 1
        assert mock_entropy.call_count == 1
        
        # Mock 값 확인
        assert result["raw_metrics"]["autonomy"] == 0.999
        assert result["raw_metrics"]["drift"] == 0.001
        assert result["raw_metrics"]["entropy"] == 42.0
    
    def test_default_observers_without_injection(self):
        """주입 없이 기본 관찰자 사용"""
        orchestrator = AlignmentDynamicsOrchestrator(
            "HIGH_DRIFT_HIGH_DIVERGENCE"
        )
        
        # 기본 구현 확인 (Mock이 아님)
        assert not isinstance(orchestrator.autonomy_obs, MockAutonomyObserver)
        assert not isinstance(orchestrator.drift_obs, MockDriftObserver)
        assert not isinstance(orchestrator.entropy, MockEntropyAnalyzer)
        
        # 정상 작동
        target = np.array([1.0, 1.0])
        states = [np.array([i * 0.1, i * 0.1]) for i in range(12)]
        result = orchestrator.run_observation_cycle(target, states, dt=0.1)
        
        # 실제 계산 결과 (Mock 값 아님)
        assert result["raw_metrics"]["autonomy"] != 0.999
        assert result["raw_metrics"]["drift"] != 0.001
        assert result["raw_metrics"]["entropy"] != 42.0


class TestObserverFactory:
    """ObserverFactory 테스트"""
    
    def test_factory_creates_default_observers(self):
        """팩토리가 기본 관찰자를 생성"""
        observers = ObserverFactory.create_all_observers(
            epsilon=1e-10,
            latent_dim=16,
        )
        
        assert "autonomy" in observers
        assert "drift" in observers
        assert "entropy" in observers
        assert "latent" in observers
        assert "trajectory" in observers
        assert "stimulus" in observers
        
        # 타입 확인
        from core.interfaces import (
            IAutonomyObserver,
            IDriftObserver,
            IEntropyAnalyzer,
        )
        
        assert isinstance(observers["autonomy"], IAutonomyObserver)
        assert isinstance(observers["drift"], IDriftObserver)
        assert isinstance(observers["entropy"], IEntropyAnalyzer)
    
    def test_factory_accepts_custom_observers(self):
        """팩토리가 커스텀 관찰자를 수용"""
        mock_autonomy = MockAutonomyObserver()
        
        observers = ObserverFactory.create_all_observers(
            custom_autonomy=mock_autonomy,
        )
        
        # 커스텀이 주입됨
        assert observers["autonomy"] is mock_autonomy
        
        # 나머지는 기본값
        assert not isinstance(observers["drift"], MockDriftObserver)
    
    def test_individual_factory_methods(self):
        """개별 팩토리 메서드 테스트"""
        autonomy = ObserverFactory.create_autonomy_observer()
        assert autonomy is not None
        
        drift = ObserverFactory.create_drift_observer()
        assert drift is not None
        
        entropy = ObserverFactory.create_entropy_analyzer(epsilon=1e-10)
        assert entropy is not None
        
        latent = ObserverFactory.create_latent_estimator(latent_dim=16)
        assert latent is not None
        
        trajectory = ObserverFactory.create_trajectory_analyzer(epsilon=1e-10)
        assert trajectory is not None
        
        stimulus = ObserverFactory.create_stimulus_generator(seed=42)
        assert stimulus is not None


class TestLooseCoupling:
    """느슨한 결합 검증"""
    
    def test_orchestrator_depends_on_interfaces_not_implementations(self):
        """Orchestrator가 인터페이스에만 의존"""
        # Mock만으로 완전히 작동 가능
        mock_autonomy = MockAutonomyObserver()
        mock_drift = MockDriftObserver()
        mock_entropy = MockEntropyAnalyzer()
        
        # 구체 클래스 import 없이 작동
        orchestrator = AlignmentDynamicsOrchestrator(
            "HIGH_DRIFT_HIGH_DIVERGENCE",
            autonomy_observer=mock_autonomy,
            drift_observer=mock_drift,
            entropy_analyzer=mock_entropy,
        )
        
        # 완전히 작동
        target = np.array([1.0, 1.0])
        states = [np.array([i * 0.1, i * 0.1]) for i in range(12)]
        result = orchestrator.run_observation_cycle(target, states, dt=0.1)
        
        assert result is not None
        assert "raw_metrics" in result
    
    def test_observers_can_be_replaced_at_runtime(self):
        """런타임에 관찰자 교체 가능"""
        # 첫 실행: 기본 관찰자
        orchestrator = AlignmentDynamicsOrchestrator(
            "HIGH_DRIFT_HIGH_DIVERGENCE"
        )
        
        target = np.array([1.0, 1.0])
        states = [np.array([i * 0.1, i * 0.1]) for i in range(12)]
        
        result1 = orchestrator.run_observation_cycle(target, states, dt=0.1)
        autonomy1 = result1["raw_metrics"]["autonomy"]
        
        # 런타임 교체
        mock_autonomy = MockAutonomyObserver()
        orchestrator.autonomy_obs = mock_autonomy
        
        result2 = orchestrator.run_observation_cycle(target, states, dt=0.1)
        autonomy2 = result2["raw_metrics"]["autonomy"]
        
        # 값이 변경됨 (Mock 값)
        assert autonomy2 == 0.999
        assert autonomy1 != autonomy2
        
        # Mock이 호출됨
        assert mock_autonomy.call_count > 0
