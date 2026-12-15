import numpy as np
from core.dynamics_metrics.entropy_flow_v2 import EntropyFlowAnalyzerV2

analyzer = EntropyFlowAnalyzerV2()

# 동일한 기하학적 경로, dt만 다름
states = [np.array([np.sin(i * 0.2), np.cos(i * 0.2)]) for i in range(50)]

print("States sample:", states[:3])
print(f"Total states: {len(states)}")

# 수동 계산으로 중간값 확인
state_arrays = [np.asarray(s, dtype=float) for s in states]
current_states = np.array(state_arrays[:-1])
next_states = np.array(state_arrays[1:])
step_vectors = next_states - current_states
step_lengths = np.linalg.norm(step_vectors, axis=1)
current_norms = np.linalg.norm(current_states, axis=1)

print(f"\nStep lengths: min={step_lengths.min():.4f}, max={step_lengths.max():.4f}, std={step_lengths.std():.4f}")
print(f"Current norms: min={current_norms.min():.4f}, max={current_norms.max():.4f}, std={current_norms.std():.4f}")

# 2D 히스토그램
joint_hist, _, _ = np.histogram2d(current_norms, step_lengths, bins=10, density=False)
print(f"\nJoint histogram sum: {joint_hist.sum()}")
print(f"Joint histogram:\n{joint_hist}")

entropy_01 = analyzer.trajectory_entropy_rate(states, dt=0.1)
entropy_10 = analyzer.trajectory_entropy_rate(states, dt=1.0)

print(f"\nEntropy with dt=0.1: {entropy_01:.6f} nat/s")
print(f"Entropy with dt=1.0: {entropy_10:.6f} nat/s")
print(f"Ratio: {entropy_01 / (entropy_10 + 1e-8):.3f}")

# 직선 테스트
print("\n=== Straight line test ===")
straight_states = [np.array([i * 0.1, i * 0.1]) for i in range(50)]
straight_entropy = analyzer.trajectory_entropy_rate(straight_states, dt=0.1)
print(f"Straight line entropy: {straight_entropy:.6f} nat/s")
