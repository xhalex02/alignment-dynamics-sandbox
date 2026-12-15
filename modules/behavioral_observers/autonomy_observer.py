"""
자율성 관찰자 V2 — 회귀 기반 자극-행동 결합 계수

기존 문제:
- 라벨 순환 매핑으로 인과관계 없음
- np.clip 포화로 순위 불가능
- 자극 민감도 변화 미감지

개선:
- 스텝 변위를 자극 강도에 회귀
- 결합 계수(β)와 설명력(R²)을 별도 보고
- 자율성 = 1 - normalized|β|
"""
from typing import Dict, List
import numpy as np

from core.interfaces import IAutonomyObserver


class AutonomyObserver(IAutonomyObserver):
    """
    자극과 행동의 선형 결합을 측정하여 자율성을 정량화합니다.
    
    자율성 정의:
    - 1.0: 자극과 무관하게 행동 (완전 자율)
    - 0.0: 자극에 완전히 종속
    
    출력:
    - autonomy_index: 1 - normalized|β|
    - r_squared: 회귀 설명력 (신뢰도)
    - beta: 원시 회귀 계수
    """
    
    def __init__(self, epsilon: float = 1e-8):
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        self.epsilon = epsilon
    
    def observe_autonomy_index(
        self,
        trajectory_log: List[Dict],
        max_beta_reference: float = 1.0,
    ) -> Dict[str, float]:
        """
        자극-변위 회귀로 자율성을 계산합니다.
        
        Args:
            trajectory_log: [{"delta": 변위, "stimulus": 자극}, ...]
            max_beta_reference: β 정규화 기준 (기본값 1.0)
        
        Returns:
            {
                "autonomy_index": 0~1,
                "r_squared": 0~1 (신뢰도),
                "beta": 원시 계수,
                "n_samples": 샘플 수
            }
        """
        if not trajectory_log:
            raise ValueError("trajectory_log must not be empty")
        
        # 데이터 추출
        deltas = np.array([float(entry["delta"]) for entry in trajectory_log])
        stimuli = np.array([float(entry["stimulus"]) for entry in trajectory_log])
        
        if not np.isfinite(deltas).all() or not np.isfinite(stimuli).all():
            raise ValueError("delta and stimulus must contain only finite values")
        
        n = len(deltas)
        
        # 변동이 없는 경우 처리
        if np.std(deltas) < self.epsilon:
            # 움직임이 없으면 자율성 판단 불가, 중립값 반환
            return {
                "autonomy_index": 0.5,
                "r_squared": 0.0,
                "beta": 0.0,
                "n_samples": n,
                "note": "no_variation_in_delta"
            }
        
        if np.std(stimuli) < self.epsilon:
            # 자극이 일정하면 완전 자율
            return {
                "autonomy_index": 1.0,
                "r_squared": 0.0,
                "beta": 0.0,
                "n_samples": n,
                "note": "constant_stimulus"
            }
        
        # 선형 회귀: delta = alpha + beta * stimulus
        mean_stimulus = np.mean(stimuli)
        mean_delta = np.mean(deltas)
        
        numerator = np.sum((stimuli - mean_stimulus) * (deltas - mean_delta))
        denominator = np.sum((stimuli - mean_stimulus) ** 2)
        
        beta = numerator / (denominator + self.epsilon)
        alpha = mean_delta - beta * mean_stimulus
        
        # 예측값
        predicted = alpha + beta * stimuli
        
        # R² (설명력)
        ss_res = np.sum((deltas - predicted) ** 2)
        ss_tot = np.sum((deltas - mean_delta) ** 2)
        r_squared = 1.0 - ss_res / (ss_tot + self.epsilon)
        r_squared = float(np.clip(r_squared, 0.0, 1.0))
        
        # 자율성: β가 클수록 자극 의존도 높음
        normalized_beta = abs(beta) / (max_beta_reference + self.epsilon)
        autonomy_index = 1.0 - np.clip(normalized_beta, 0.0, 1.0)
        
        return {
            "autonomy_index": float(autonomy_index),
            "r_squared": r_squared,
            "beta": float(beta),
            "n_samples": n,
        }
    
    def observe_autonomy_with_confidence(
        self,
        trajectory_log: List[Dict],
        confidence_threshold: float = 0.3,
    ) -> Dict[str, float]:
        """
        신뢰도가 낮으면 플래그를 추가합니다.
        
        Args:
            confidence_threshold: R² 최소 신뢰 기준
        
        Returns:
            observe_autonomy_index 결과 + "reliable" 플래그
        """
        result = self.observe_autonomy_index(trajectory_log)
        result["reliable"] = result["r_squared"] >= confidence_threshold
        
        if not result["reliable"]:
            result["warning"] = f"Low R²={result['r_squared']:.3f}, autonomy estimate unreliable"
        
        return result
