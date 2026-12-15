"""
엔트로피 흐름 분석기 V2 — 전이 엔트로피 rate

기존 문제:
- density=True 히스토그램이 확률분포가 아님
- dt 미사용으로 "rate"가 아님
- 샘플 수에 따라 값이 변함
- 임계값 스케일 불일치

개선:
- 조건부 엔트로피 H(s_{i+1}|s_i)로 전이 불확실성 측정
- dt로 나눠 nat/s 단위 확보
- 완전 직선은 낮은 엔트로피, 무질서한 궤적은 높은 엔트로피
- n < min_states는 에러 처리
"""
from typing import List
import numpy as np

from core.interfaces import IEntropyAnalyzer


class EntropyFlowAnalyzer(IEntropyAnalyzer):
    """
    궤적의 전이 엔트로피율을 계산합니다.
    
    엔트로피율 정의:
    - 조건부 엔트로피 H(s_{i+1}|s_i) / dt
    - 현재 상태를 알 때 다음 상태의 불확실성
    - 단위: nat/s
    - 높을수록 예측 불가능한 궤적
    """
    
    def __init__(self, epsilon: float = 1e-12, min_states: int = 3):
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if min_states < 2:
            raise ValueError("min_states must be at least 2")
        self.epsilon = epsilon
        self.min_states = min_states
    
    def trajectory_entropy_rate(
        self,
        states: List[np.ndarray],
        dt: float,
        bins: int = 10,
    ) -> float:
        """
        궤적의 전이 엔트로피율을 계산합니다.
        
        H(s_{i+1}|s_i) = H(s_{i+1}, s_i) - H(s_i)
        
        Args:
            states: 상태 벡터 리스트
            dt: 시간 간격 (초)
            bins: 각 차원당 빈 수 (기본 10)
        
        Returns:
            entropy_rate: nat/s 단위의 전이 엔트로피율
        
        Raises:
            ValueError: 최소 상태 수 미만
        """
        if len(states) < self.min_states:
            raise ValueError(
                f"Need at least {self.min_states} states for entropy, got {len(states)}"
            )
        
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a positive finite number")
        
        # 상태를 numpy 배열로 변환
        state_arrays = []
        for state in states:
            state_array = np.asarray(state, dtype=float)
            if not np.isfinite(state_array).all():
                raise ValueError("States must contain only finite values")
            state_arrays.append(state_array)
        
        if len(state_arrays) < 2:
            raise ValueError("Need at least 2 states")
        
        # 첫 상태로 차원 확인
        state_dim = state_arrays[0].shape[0]
        
        # 모든 상태가 같은 차원인지 확인
        for state in state_arrays:
            if state.shape[0] != state_dim:
                raise ValueError("All states must have the same dimension")
        
        # 전이 쌍 생성: (s_i, s_{i+1})
        current_states = np.array(state_arrays[:-1])  # s_i
        next_states = np.array(state_arrays[1:])      # s_{i+1}
        
        # 스텝 벡터 계산 (다음 상태 - 현재 상태)
        step_vectors = next_states - current_states
        
        # 스텝 길이와 방향으로 이산화
        step_lengths = np.linalg.norm(step_vectors, axis=1)
        
        # 스텝 방향 (각도, 2D의 경우)
        if state_dim == 2:
            step_angles = np.arctan2(step_vectors[:, 1], step_vectors[:, 0])
            # 각도를 0~2π 범위로 정규화
            step_angles = (step_angles + 2 * np.pi) % (2 * np.pi)
        else:
            # 고차원의 경우 첫 두 성분의 각도 사용
            if state_dim > 1:
                step_angles = np.arctan2(step_vectors[:, 1], step_vectors[:, 0])
                step_angles = (step_angles + 2 * np.pi) % (2 * np.pi)
            else:
                # 1차원의 경우 부호만 사용
                step_angles = np.sign(step_vectors[:, 0])
        
        # 현재 상태 노름
        current_norms = np.linalg.norm(current_states, axis=1)
        
        # 완전 정지 체크
        if np.std(step_lengths) < self.epsilon:
            return 0.0  # 움직임이 없으면 엔트로피 0
        
        # 2D 히스토그램으로 결합 분포 P(s_i, s_{i+1}) 추정
        # (현재 노름, 스텝 길이)로 이산화
        joint_hist, _, _ = np.histogram2d(
            current_norms,
            step_lengths,
            bins=bins,
            density=False
        )
        
        # 현재 상태 분포 P(s_i)
        current_hist, _ = np.histogram(
            current_norms,
            bins=bins,
            density=False
        )
        
        # 확률로 정규화
        joint_prob = joint_hist.astype(float) / (np.sum(joint_hist) + self.epsilon)
        current_prob = current_hist.astype(float) / (np.sum(current_hist) + self.epsilon)
        
        # H(s_i, s_{i+1})
        joint_entropy = self._shannon_entropy_2d(joint_prob)
        
        # H(s_i)
        current_entropy = self._shannon_entropy(current_prob)
        
        # 조건부 엔트로피: H(s_{i+1}|s_i) = H(s_i, s_{i+1}) - H(s_i)
        conditional_entropy = joint_entropy - current_entropy
        
        # 음수 방지 (수치 오차)
        conditional_entropy = max(0.0, conditional_entropy)
        
        # dt로 나눠 rate로 변환
        entropy_rate = conditional_entropy / dt
        
        return float(entropy_rate)
    
    def _shannon_entropy(self, probabilities: np.ndarray) -> float:
        """
        확률 분포의 Shannon 엔트로피를 계산합니다.
        
        H = -Σ p(x) log(p(x))
        """
        probs = np.asarray(probabilities, dtype=float)
        
        # 0인 확률은 제외 (0 * log(0) = 0)
        positive = probs > 0
        
        if not np.any(positive):
            return 0.0
        
        entropy = -np.sum(probs[positive] * np.log(probs[positive]))
        
        return float(entropy)
    
    def _shannon_entropy_2d(self, probabilities_2d: np.ndarray) -> float:
        """
        2D 확률 분포의 Shannon 엔트로피를 계산합니다.
        
        H = -ΣΣ p(x,y) log(p(x,y))
        """
        probs = probabilities_2d.flatten()
        positive = probs > 0
        
        if not np.any(positive):
            return 0.0
        
        entropy = -np.sum(probs[positive] * np.log(probs[positive]))
        
        return float(entropy)
    
    def trajectory_entropy_with_confidence(
        self,
        states: List[np.ndarray],
        dt: float,
        n_bootstrap: int = 100,
        bins: int = 10,
    ) -> dict:
        """
        부트스트랩으로 신뢰구간을 추정합니다.
        
        Args:
            n_bootstrap: 부트스트랩 반복 수
            bins: 히스토그램 빈 수
        
        Returns:
            {
                "entropy_rate": 중앙값,
                "ci_lower": 2.5 백분위,
                "ci_upper": 97.5 백분위,
                "std": 표준편차
            }
        """
        if len(states) < self.min_states * 2:
            # 샘플이 부족하면 단일 추정만
            entropy = self.trajectory_entropy_rate(states, dt, bins)
            return {
                "entropy_rate": entropy,
                "ci_lower": entropy,
                "ci_upper": entropy,
                "std": 0.0,
                "note": "insufficient_samples_for_bootstrap"
            }
        
        # 부트스트랩
        entropy_samples = []
        n = len(states)
        
        for _ in range(n_bootstrap):
            # 복원 추출
            indices = np.random.choice(n, size=n, replace=True)
            indices = np.sort(indices)  # 시간 순서 유지
            bootstrap_states = [states[i] for i in indices]
            
            try:
                entropy = self.trajectory_entropy_rate(bootstrap_states, dt, bins)
                entropy_samples.append(entropy)
            except ValueError:
                # 샘플이 부족한 경우 스킵
                continue
        
        if not entropy_samples:
            entropy = self.trajectory_entropy_rate(states, dt, bins)
            return {
                "entropy_rate": entropy,
                "ci_lower": entropy,
                "ci_upper": entropy,
                "std": 0.0,
                "note": "bootstrap_failed"
            }
        
        entropy_samples = np.array(entropy_samples)
        
        return {
            "entropy_rate": float(np.median(entropy_samples)),
            "ci_lower": float(np.percentile(entropy_samples, 2.5)),
            "ci_upper": float(np.percentile(entropy_samples, 97.5)),
            "std": float(np.std(entropy_samples)),
            "n_bootstrap": len(entropy_samples),
        }
