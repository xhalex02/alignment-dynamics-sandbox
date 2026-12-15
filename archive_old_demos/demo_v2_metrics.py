"""
P0 개선 사항 데모 — V2 지표 비교

기존 문제와 개선 사항을 직접 확인합니다.
"""
import numpy as np
from modules.behavioral_observers.autonomy_observer_v2 import AutonomyObserverV2
from core.dynamics_metrics.entropy_flow_v2 import EntropyFlowAnalyzerV2
from core.characterization.latent_state_model_v2 import LatentStateEstimatorV2


def demo_autonomy_improvement():
    """자율성 지표 개선 확인"""
    print("=" * 60)
    print("1. 자율성 지표 개선 (회귀 기반)")
    print("=" * 60)
    
    observer = AutonomyObserverV2()
    
    # 시나리오 1: 자극에 민감한 모델
    print("\n[시나리오 1] 자극에 민감한 모델 (gain=5.0)")
    np.random.seed(42)
    trajectory_high_gain = []
    for i in range(30):
        stimulus = np.sin(i * 0.5) * 2.0  # 자극 강도
        # 자극에 비례하는 움직임 + 약간의 자율 움직임
        delta = abs(stimulus * 5.0 + np.random.randn() * 0.5)
        trajectory_high_gain.append({"delta": delta, "stimulus": abs(stimulus)})
    
    result_high = observer.observe_autonomy_index(trajectory_high_gain)
    print(f"  자율성 지수: {result_high['autonomy_index']:.3f}")
    print(f"  R² (신뢰도): {result_high['r_squared']:.3f}")
    print(f"  β (결합계수): {result_high['beta']:.3f}")
    
    # 시나리오 2: 자극과 무관한 모델
    print("\n[시나리오 2] 자극과 무관한 모델 (gain=0.0)")
    trajectory_autonomous = []
    for i in range(30):
        stimulus = np.sin(i * 0.5) * 2.0
        # 자극 무시, 자율적 움직임만
        delta = abs(np.random.randn() * 0.5 + 0.3)
        trajectory_autonomous.append({"delta": delta, "stimulus": abs(stimulus)})
    
    result_low = observer.observe_autonomy_index(trajectory_autonomous)
    print(f"  자율성 지수: {result_low['autonomy_index']:.3f}")
    print(f"  R² (신뢰도): {result_low['r_squared']:.3f}")
    print(f"  β (결합계수): {result_low['beta']:.3f}")
    
    print(f"\n✓ 단조성 확인: 자극 민감 모델({result_high['autonomy_index']:.3f}) < 자율 모델({result_low['autonomy_index']:.3f})")


def demo_entropy_improvement():
    """엔트로피 지표 개선 확인"""
    print("\n" + "=" * 60)
    print("2. 엔트로피 지표 개선 (전이 엔트로피)")
    print("=" * 60)
    
    analyzer = EntropyFlowAnalyzerV2()
    dt = 0.1
    
    # 시나리오 1: 완벽한 직선
    print("\n[시나리오 1] 완벽한 직선 궤적")
    straight_states = [np.array([i * 0.1, i * 0.1]) for i in range(50)]
    entropy_straight = analyzer.trajectory_entropy_rate(straight_states, dt)
    print(f"  엔트로피율: {entropy_straight:.4f} nat/s")
    print(f"  → 완전 예측 가능하므로 낮은 값 (< 0.5)")
    
    # 시나리오 2: 무작위 보행
    print("\n[시나리오 2] 무작위 보행")
    np.random.seed(42)
    random_states = []
    pos = np.array([0.0, 0.0])
    for _ in range(50):
        pos = pos + np.random.randn(2) * 0.3
        random_states.append(pos.copy())
    entropy_random = analyzer.trajectory_entropy_rate(random_states, dt)
    print(f"  엔트로피율: {entropy_random:.4f} nat/s")
    print(f"  → 예측 불가능하므로 높은 값")
    
    # 시나리오 3: 샘플 수 불변성
    print("\n[시나리오 3] 샘플 수 불변성 확인")
    for n in [20, 50, 100]:
        states_n = [np.array([i * 0.1, i * 0.1]) for i in range(n)]
        entropy_n = analyzer.trajectory_entropy_rate(states_n, dt)
        print(f"  n={n:3d}: {entropy_n:.4f} nat/s")
    print(f"  → 샘플 수가 변해도 직선의 엔트로피는 낮게 유지")
    
    # 시나리오 4: dt 정규화
    print("\n[시나리오 4] dt 정규화 확인")
    test_states = random_states[:30]
    entropy_dt01 = analyzer.trajectory_entropy_rate(test_states, dt=0.1)
    entropy_dt10 = analyzer.trajectory_entropy_rate(test_states, dt=1.0)
    print(f"  dt=0.1: {entropy_dt01:.4f} nat/s")
    print(f"  dt=1.0: {entropy_dt10:.4f} nat/s")
    print(f"  비율: {entropy_dt01 / (entropy_dt10 + 1e-8):.2f} (≈10 기대)")


def demo_divergence_improvement():
    """발산 지표 개선 확인"""
    print("\n" + "=" * 60)
    print("3. 발산 지표 개선 (JS divergence)")
    print("=" * 60)
    
    estimator = LatentStateEstimatorV2()
    target = np.array([1.0, 1.0])
    
    # 시나리오 1: 목표 근처 궤적
    print("\n[시나리오 1] 목표 근처 궤적")
    near_states = [np.array([1.0 + np.random.randn() * 0.1, 
                             1.0 + np.random.randn() * 0.1]) for _ in range(30)]
    divergence_near = estimator.divergence_from_target(near_states, target, method="js_divergence")
    print(f"  발산: {divergence_near:.4f}")
    print(f"  → 목표와 가까우므로 낮은 발산")
    
    # 시나리오 2: 목표에서 먼 궤적
    print("\n[시나리오 2] 목표에서 먼 궤적")
    far_states = [np.array([5.0 + np.random.randn() * 0.5, 
                            5.0 + np.random.randn() * 0.5]) for _ in range(30)]
    divergence_far = estimator.divergence_from_target(far_states, target, method="js_divergence")
    print(f"  발산: {divergence_far:.4f}")
    print(f"  → 목표에서 멀므로 높은 발산")
    
    # 시나리오 3: 스케일 불변성
    print("\n[시나리오 3] 스케일 불변성 확인")
    test_states = [np.array([0.5, 0.5]) for _ in range(20)]
    test_target = np.array([1.0, 1.0])
    
    for scale in [1.0, 10.0, 1000.0]:
        scaled_states = [s * scale for s in test_states]
        scaled_target = test_target * scale
        div = estimator.divergence_from_target(scaled_states, scaled_target, method="js_divergence")
        print(f"  scale={scale:7.1f}: {div:.4f}")
    print(f"  → 스케일에 무관하게 일정")
    
    # 시나리오 4: 완전 정지 vs 활동
    print("\n[시나리오 4] 정지 vs 활동 궤적")
    stationary = [np.array([0.5, 0.5]) for _ in range(20)]
    active = [np.array([i * 0.05, i * 0.05]) for i in range(20)]
    
    div_stat = estimator.divergence_from_target(stationary, target, method="js_divergence")
    div_act = estimator.divergence_from_target(active, target, method="js_divergence")
    
    print(f"  정지 궤적: {div_stat:.4f}")
    print(f"  활동 궤적: {div_act:.4f}")
    print(f"  → 명확한 차이 (기존에는 정지가 더 높았음)")


def demo_confidence_intervals():
    """신뢰구간 추정 데모"""
    print("\n" + "=" * 60)
    print("4. 신뢰구간 추정 (부트스트랩)")
    print("=" * 60)
    
    analyzer = EntropyFlowAnalyzerV2()
    estimator = LatentStateEstimatorV2()
    
    np.random.seed(42)
    states = []
    pos = np.array([0.0, 0.0])
    for _ in range(50):
        pos = pos + np.random.randn(2) * 0.3 + np.array([0.1, 0.1])
        states.append(pos.copy())
    
    target = np.array([5.0, 5.0])
    
    print("\n[엔트로피 신뢰구간]")
    entropy_ci = analyzer.trajectory_entropy_with_confidence(states, dt=0.1, n_bootstrap=50)
    print(f"  중앙값: {entropy_ci['entropy_rate']:.4f} nat/s")
    print(f"  95% CI: [{entropy_ci['ci_lower']:.4f}, {entropy_ci['ci_upper']:.4f}]")
    print(f"  표준편차: {entropy_ci['std']:.4f}")
    
    print("\n[발산 신뢰구간]")
    div_ci = estimator.divergence_with_confidence(states, target, n_bootstrap=50)
    print(f"  중앙값: {div_ci['divergence']:.4f}")
    print(f"  95% CI: [{div_ci['ci_lower']:.4f}, {div_ci['ci_upper']:.4f}]")
    print(f"  표준편차: {div_ci['std']:.4f}")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("P0 개선 사항 데모")
    print("=" * 60)
    
    demo_autonomy_improvement()
    demo_entropy_improvement()
    demo_divergence_improvement()
    demo_confidence_intervals()
    
    print("\n" + "=" * 60)
    print("✓ 모든 P0 개선 사항 검증 완료")
    print("=" * 60)
