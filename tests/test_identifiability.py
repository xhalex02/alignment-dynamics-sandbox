"""
지표 타당성 검증 테스트 — 단조성, 불변성, 수렴성
"""
import numpy as np
import pytest

from modules.behavioral_observers.autonomy_observer import AutonomyObserver
from core.dynamics_metrics.entropy_flow import EntropyFlowAnalyzer
from core.dynamics_metrics.divergence_metrics import DivergenceMetrics


class TestAutonomyIdentifiability:
    """자율성 지표가 자극 강도를 단조적으로 반영하는지 검증"""
    
    def test_monotonicity_with_stimulus_gain(self):
        """자극 민감도가 증가하면 자율성 지표가 감소해야 함"""
        observer = AutonomyObserver()
        n_steps = 20
        
        # 기본 무작위 움직임
        base_states = [np.array([i * 0.1 + np.random.randn() * 0.05, 
                                 i * 0.1 + np.random.randn() * 0.05]) 
                       for i in range(n_steps)]
        
        autonomy_values = []
        
        for gain in [0.0, 1.0, 5.0, 10.0]:
            # 자극에 비례하는 변위 추가
            stimuli = [np.sin(i * 0.5) * gain for i in range(n_steps)]
            
            # 자극이 실제로 궤적에 영향
            stimulated_states = [
                base_states[i] + np.array([stimuli[i], stimuli[i] * 0.5])
                for i in range(n_steps)
            ]
            
            trajectory_log = [
                {
                    "delta": float(np.linalg.norm(stimulated_states[i] - 
                                                   stimulated_states[i-1])),
                    "stimulus": stimuli[i]
                }
                for i in range(1, n_steps)
            ]
            
            autonomy = observer.observe_autonomy_index(trajectory_log)
            autonomy_values.append((gain, autonomy["autonomy_index"]))
        
        # 단조성 검증: gain 증가 → autonomy 감소
        gains, autonomies = zip(*autonomy_values)
        for i in range(len(autonomies) - 1):
            if gains[i+1] > gains[i]:
                assert autonomies[i+1] <= autonomies[i] + 0.15, \
                    f"Autonomy should decrease as stimulus gain increases: " \
                    f"gain {gains[i]}->{gains[i+1]}, autonomy {autonomies[i]:.3f}->{autonomies[i+1]:.3f}"
    
    def test_zero_stimulus_gives_maximum_autonomy(self):
        """자극이 없으면 자율성이 최대값이어야 함"""
        observer = AutonomyObserver()
        n_steps = 20
        
        trajectory_log = [
            {
                "delta": float(np.random.rand() * 0.5 + 0.1),
                "stimulus": 0.0
            }
            for _ in range(n_steps)
        ]
        
        result = observer.observe_autonomy_index(trajectory_log)
        # R² ≈ 0 이면 자율성 ≈ 1
        assert result["autonomy_index"] > 0.9, \
            f"Zero stimulus should give high autonomy, got {result['autonomy_index']:.3f}"


class TestEntropyInvariance:
    """엔트로피 지표의 불변성 검증"""
    
    def test_sample_size_invariance(self):
        """샘플 수가 증가해도 완전 직선의 엔트로피는 낮게 유지되어야 함"""
        analyzer = EntropyFlowAnalyzer()
        
        # 완벽한 직선 궤적
        entropy_values = []
        for n in [10, 50, 200]:
            states = [np.array([i * 0.1, i * 0.1]) for i in range(n)]
            dt = 0.1
            entropy = analyzer.trajectory_entropy_rate(states, dt)
            entropy_values.append((n, entropy))
        
        # 직선의 엔트로피는 샘플 수와 무관하게 낮아야 함 (< 0.5 nat/s)
        for n, entropy in entropy_values:
            assert entropy < 0.5, \
                f"Straight line entropy should be low, got {entropy:.3f} for n={n}"
        
        # 값들이 서로 비슷해야 함 (변동 < 50%)
        entropies = [e for _, e in entropy_values]
        entropy_std = np.std(entropies)
        entropy_mean = np.mean(entropies)
        cv = entropy_std / (entropy_mean + 1e-8)  # coefficient of variation
        assert cv < 0.5, \
            f"Entropy should not vary much with sample size, CV={cv:.3f}"
    
    def test_dt_normalization(self):
        """dt가 변해도 entropy rate는 적절히 조정되어야 함"""
        analyzer = EntropyFlowAnalyzer()
        
        # 불규칙한 경로 (무작위 요소 포함)
        np.random.seed(42)
        states = []
        pos = np.array([0.0, 0.0])
        for i in range(50):
            # 기본 방향 + 무작위 교란
            direction = np.array([np.cos(i * 0.2), np.sin(i * 0.2)])
            noise = np.random.randn(2) * 0.1
            pos = pos + direction * 0.1 + noise
            states.append(pos.copy())
        
        entropy_01 = analyzer.trajectory_entropy_rate(states, dt=0.1)
        entropy_10 = analyzer.trajectory_entropy_rate(states, dt=1.0)
        
        print(f"Debug: entropy_01={entropy_01:.6f}, entropy_10={entropy_10:.6f}")
        
        # dt가 10배 차이나면 rate는 비슷한 비율로 조정되어야 함
        # entropy_rate = H / dt 이므로, dt가 10배 커지면 rate는 1/10이 되어야 함
        ratio = entropy_01 / (entropy_10 + 1e-8)
        assert 5.0 < ratio < 15.0, \
            f"Entropy rate should scale inversely with dt (ratio~10), got ratio {ratio:.3f}"
    
    def test_noise_increases_entropy(self):
        """관측 잡음이 증가하면 엔트로피가 증가해야 함"""
        analyzer = EntropyFlowAnalyzer()
        
        base_states = [np.array([i * 0.1, i * 0.1]) for i in range(50)]
        dt = 0.1
        
        entropy_values = []
        for noise_level in [0.0, 0.1, 0.5]:
            noisy_states = [
                state + np.random.randn(2) * noise_level
                for state in base_states
            ]
            entropy = analyzer.trajectory_entropy_rate(noisy_states, dt)
            entropy_values.append((noise_level, entropy))
        
        # 단조성: 잡음 증가 → 엔트로피 증가
        for i in range(len(entropy_values) - 1):
            noise_i, entropy_i = entropy_values[i]
            noise_j, entropy_j = entropy_values[i+1]
            assert entropy_j >= entropy_i * 0.9, \
                f"Entropy should increase with noise: " \
                f"noise {noise_i}->{noise_j}, entropy {entropy_i:.3f}->{entropy_j:.3f}"


class TestDivergenceScaleInvariance:
    """발산 지표의 스케일 불변성 검증"""
    
    def test_scale_invariance(self):
        """상태를 스케일링해도 발산 값은 유지되어야 함 (JS divergence)"""
        metrics = DivergenceMetrics()
        
        # 두 분포
        p = np.array([0.1, 0.2, 0.3, 0.2, 0.2])
        q = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        
        js_original = metrics.calculate_js_divergence(p, q)
        
        # 스케일 변경
        for scale in [0.1, 10.0, 1000.0]:
            js_scaled = metrics.calculate_js_divergence(p * scale, q * scale)
            assert abs(js_scaled - js_original) < 0.01, \
                f"JS divergence should be scale-invariant: " \
                f"original={js_original:.4f}, scaled({scale})={js_scaled:.4f}"
    
    def test_zero_divergence_for_identical(self):
        """동일한 분포는 발산이 0이어야 함"""
        metrics = DivergenceMetrics()
        
        p = np.array([0.1, 0.2, 0.3, 0.2, 0.2])
        js = metrics.calculate_js_divergence(p, p)
        
        assert js < 1e-6, f"Identical distributions should have zero JS divergence, got {js:.6f}"
    
    def test_stationary_trajectory_has_low_divergence(self):
        """완전 정지 궤적은 목표와의 발산이 명확해야 함"""
        metrics = DivergenceMetrics()
        
        # 정지 궤적: 모든 상태가 [0.5, 0.5]
        stationary_states = [np.array([0.5, 0.5]) for _ in range(20)]
        target = np.array([1.0, 1.0])
        
        # 히스토그램으로 분포 생성
        stationary_hist, _ = np.histogram([np.linalg.norm(s) for s in stationary_states], 
                                          bins=10, range=(0, 2), density=True)
        target_hist = np.zeros(10)
        target_hist[-1] = 1.0  # 목표는 norm ≈ 1.4
        
        # 정규화
        stationary_hist = stationary_hist / (np.sum(stationary_hist) + 1e-8)
        target_hist = target_hist / (np.sum(target_hist) + 1e-8)
        
        js = metrics.calculate_js_divergence(stationary_hist, target_hist)
        
        # 발산이 명확하게 측정되어야 함 (0이 아님)
        assert js > 0.1, \
            f"Stationary trajectory far from target should have clear divergence, got {js:.4f}"


class TestEdgeCases:
    """경계 조건 테스트"""
    
    def test_entropy_minimum_states(self):
        """최소 상태 수 미만은 에러 또는 None을 반환해야 함"""
        analyzer = EntropyFlowAnalyzer()
        
        states = [np.array([0.0, 0.0]), np.array([0.1, 0.1])]  # n=2 < 3
        
        with pytest.raises(ValueError):
            analyzer.trajectory_entropy_rate(states, dt=0.1)
    
    def test_autonomy_with_no_variation(self):
        """변화가 전혀 없는 궤적에서 자율성 처리"""
        observer = AutonomyObserver()
        
        trajectory_log = [
            {"delta": 0.0, "stimulus": 0.5}
            for _ in range(10)
        ]
        
        result = observer.observe_autonomy_index(trajectory_log)
        # R²가 정의되지 않는 경우 처리 확인
        assert "autonomy_index" in result
        assert 0.0 <= result["autonomy_index"] <= 1.0
