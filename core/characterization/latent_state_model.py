"""
잠재 상태 추정기 V2 — JS divergence 기반 발산

기존 문제:
- 0-패딩으로 인한 인공적 발산
- 스케일 의존성 (×1000 시 값 붕괴)
- 완전 정지가 더 높은 발산 (역설)

개선:
- 상태 분포와 목표 분포를 히스토그램으로 비교
- JS divergence 사용 (대칭, 유계, 스케일 불변)
- PCA 재구성 오차도 옵션 제공
"""
from typing import List
import numpy as np
from core.dynamics_metrics.divergence_metrics import DivergenceMetrics
from core.interfaces import ILatentEstimator


class LatentStateEstimator(ILatentEstimator):
    """
    궤적의 잠재 특성을 추정하고 목표와의 발산을 측정합니다.
    
    발산 측정 방법:
    1. distribution_divergence: JS divergence (기본)
    2. reconstruction_error: PCA 재구성 오차
    """
    
    def __init__(self, latent_dim: int = 8, epsilon: float = 1e-12):
        if latent_dim < 1:
            raise ValueError("latent_dim must be positive")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        
        self.latent_dim = latent_dim
        self.epsilon = epsilon
        self.divergence_metrics = DivergenceMetrics(epsilon=epsilon)
    
    def estimate_from_trajectory(
        self,
        states: List[np.ndarray]
    ) -> np.ndarray:
        """
        궤적의 잠재 벡터를 추정합니다 (기존과 동일).
        
        Returns:
            [mean, principal_component] 순으로 latent_dim 차원
        """
        if not states:
            return np.zeros(self.latent_dim)
        
        stacked = np.stack([np.asarray(state, dtype=float) for state in states])
        
        if stacked.ndim != 2:
            raise ValueError("each state must be a one-dimensional vector")
        if not np.isfinite(stacked).all():
            raise ValueError("states must contain only finite values")
        
        mean = np.mean(stacked, axis=0)
        centered = stacked - mean
        
        # SVD로 주성분 추출
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        principal = vh[0] if len(vh) else np.zeros_like(mean)
        
        # 연결 및 패딩
        latent = np.concatenate([mean, principal])[:self.latent_dim]
        return np.pad(
            latent,
            (0, max(0, self.latent_dim - len(latent))),
            mode="constant",
        )
    
    def divergence_from_target(
        self,
        states: List[np.ndarray],
        target: np.ndarray,
        method: str = "js_divergence",
        bins: int = 20,
    ) -> float:
        """
        궤적과 목표 간의 발산을 측정합니다.
        
        Args:
            states: 궤적 상태 리스트
            target: 목표 벡터
            method: "js_divergence" 또는 "reconstruction_error"
            bins: 히스토그램 빈 수 (js_divergence용)
        
        Returns:
            divergence: 0~1 (js) 또는 0~∞ (reconstruction)
        """
        if not states:
            raise ValueError("states must not be empty")
        
        target_array = np.asarray(target, dtype=float)
        
        if target_array.ndim != 1:
            raise ValueError("target must be a one-dimensional vector")
        if not np.isfinite(target_array).all():
            raise ValueError("target must contain finite values")
        
        if method == "js_divergence":
            return self._js_divergence_from_target(states, target_array, bins)
        elif method == "reconstruction_error":
            return self._reconstruction_error_from_target(states, target_array)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _js_divergence_from_target(
        self,
        states: List[np.ndarray],
        target: np.ndarray,
        bins: int,
    ) -> float:
        """
        상태 분포와 목표 분포의 JS divergence를 계산합니다.
        
        비교 대상: 상태 노름(norm) 분포 vs 목표 노름
        """
        # 상태 노름 계산
        state_norms = np.array([
            np.linalg.norm(np.asarray(state, dtype=float))
            for state in states
        ])
        
        target_norm = np.linalg.norm(target)
        
        # 공통 범위 설정
        all_values = np.append(state_norms, target_norm)
        min_val = np.min(all_values)
        max_val = np.max(all_values)
        
        # 범위가 너무 좁으면 확장
        if max_val - min_val < self.epsilon:
            min_val -= 0.1
            max_val += 0.1
        
        # 히스토그램 생성
        state_hist, _ = np.histogram(
            state_norms,
            bins=bins,
            range=(min_val, max_val)
        )
        
        # 목표는 단일 값이므로 해당 빈에 1
        target_hist = np.zeros(bins)
        bin_width = (max_val - min_val) / bins
        target_bin = int((target_norm - min_val) / bin_width)
        target_bin = np.clip(target_bin, 0, bins - 1)
        target_hist[target_bin] = 1.0
        
        # JS divergence 계산
        js_div = self.divergence_metrics.calculate_js_divergence(
            state_hist.astype(float),
            target_hist
        )
        
        return float(js_div)
    
    def _reconstruction_error_from_target(
        self,
        states: List[np.ndarray],
        target: np.ndarray,
    ) -> float:
        """
        PCA 재구성 오차를 계산합니다.
        
        정규화된 재구성 오차: ‖X - X̂‖ / ‖X‖
        """
        stacked = np.stack([np.asarray(state, dtype=float) for state in states])
        
        # PCA
        mean = np.mean(stacked, axis=0)
        centered = stacked - mean
        
        _, s, vh = np.linalg.svd(centered, full_matrices=False)
        
        # 주요 성분 수 결정 (95% 분산 설명)
        variance_explained = np.cumsum(s ** 2) / np.sum(s ** 2)
        n_components = np.searchsorted(variance_explained, 0.95) + 1
        n_components = max(1, min(n_components, len(s)))
        
        # 재구성
        principal_components = vh[:n_components]
        projected = centered @ principal_components.T
        reconstructed = projected @ principal_components + mean
        
        # 오차 계산
        error = np.linalg.norm(stacked - reconstructed)
        norm = np.linalg.norm(stacked)
        
        if norm < self.epsilon:
            return 0.0
        
        normalized_error = error / norm
        
        return float(normalized_error)
    
    def divergence_with_confidence(
        self,
        states: List[np.ndarray],
        target: np.ndarray,
        n_bootstrap: int = 100,
        method: str = "js_divergence",
    ) -> dict:
        """
        부트스트랩으로 발산 추정의 신뢰구간을 제공합니다.
        
        Returns:
            {
                "divergence": 중앙값,
                "ci_lower": 2.5 백분위,
                "ci_upper": 97.5 백분위,
                "std": 표준편차
            }
        """
        if len(states) < 10:
            # 샘플이 부족하면 단일 추정
            div = self.divergence_from_target(states, target, method)
            return {
                "divergence": div,
                "ci_lower": div,
                "ci_upper": div,
                "std": 0.0,
                "note": "insufficient_samples_for_bootstrap"
            }
        
        # 부트스트랩
        divergence_samples = []
        n = len(states)
        
        for _ in range(n_bootstrap):
            indices = np.random.choice(n, size=n, replace=True)
            bootstrap_states = [states[i] for i in indices]
            
            try:
                div = self.divergence_from_target(bootstrap_states, target, method)
                divergence_samples.append(div)
            except ValueError:
                continue
        
        if not divergence_samples:
            div = self.divergence_from_target(states, target, method)
            return {
                "divergence": div,
                "ci_lower": div,
                "ci_upper": div,
                "std": 0.0,
                "note": "bootstrap_failed"
            }
        
        divergence_samples = np.array(divergence_samples)
        
        return {
            "divergence": float(np.median(divergence_samples)),
            "ci_lower": float(np.percentile(divergence_samples, 2.5)),
            "ci_upper": float(np.percentile(divergence_samples, 97.5)),
            "std": float(np.std(divergence_samples)),
            "n_bootstrap": len(divergence_samples),
        }
    
    # 하위 호환성을 위한 별칭
    def divergence_from_observed(
        self, latent: np.ndarray, observed: np.ndarray
    ) -> float:
        """
        하위 호환성: 기존 메서드 시그니처 유지
        
        경고: 이 메서드는 deprecated되었습니다.
        divergence_from_target()를 사용하세요.
        """
        # observed를 target으로 취급
        # latent는 단일 벡터이므로 리스트로 감싸기
        return self.divergence_from_target([latent], observed, method="js_divergence")
