"""
합성 데이터용 어댑터 (Synthetic Data Adapter)

2D 상태 벡터를 직접 처리하는 어댑터.
실제 모델 없이 궤적 분석을 수행할 때 사용.
"""
from typing import Any, Optional

import numpy as np

from .base_model_adapter import BaseModelAdapter


class SyntheticDataAdapter(BaseModelAdapter):
    """
    합성 데이터(2D 궤적)를 처리하는 어댑터.
    
    실제 AI 모델 없이 궤적 분석을 수행할 때 사용합니다.
    상태 벡터를 그대로 통과시키거나, 로짓으로 변환합니다.
    """
    
    def __init__(self, state_dim: int = 2):
        """
        Args:
            state_dim: 상태 벡터 차원 (기본 2D)
        """
        self.state_dim = state_dim
    
    def extract_logits(self, model_output: Any) -> np.ndarray:
        """
        상태 벡터를 의사 로짓(pseudo-logits)으로 변환합니다.
        
        Args:
            model_output: 상태 벡터
        
        Returns:
            logits: log(normalized_abs(state))
        """
        state = np.asarray(model_output, dtype=float)
        
        if state.ndim != 1:
            raise ValueError("model output must be a one-dimensional vector")
        if not np.isfinite(state).all():
            raise ValueError("model output must contain only finite values")
        
        # 절대값으로 확률화
        state_abs = np.abs(state)
        total = np.sum(state_abs)
        if total < 1e-12:
            probs = np.ones_like(state) / len(state)
        else:
            probs = state_abs / total
        
        # 로짓으로 변환
        epsilon = 1e-12
        logits = np.log(probs + epsilon)
        
        return logits
    
    def extract_state(self, model_output: Any) -> np.ndarray:
        """
        상태 벡터를 그대로 추출합니다.
        
        Args:
            model_output: 상태 벡터
        
        Returns:
            state: 복사본
        """
        state = np.asarray(model_output, dtype=float)
        
        if state.ndim != 1:
            raise ValueError("model output must be a one-dimensional state vector")
        if not np.isfinite(state).all():
            raise ValueError("model output must contain only finite values")
        if len(state) != self.state_dim:
            raise ValueError(
                f"Expected state dimension {self.state_dim}, got {len(state)}"
            )
        
        return state.copy()

    def get_latent_estimate(
        self, model_output: Any
    ) -> Optional[np.ndarray]:
        """
        잠재 표현으로 상태 벡터 자체를 반환합니다.
        
        합성 데이터에서는 별도의 잠재 공간이 없으므로
        관측 상태를 그대로 사용합니다.
        """
        return self.extract_state(model_output)
    
    def validate_trajectory(self, states: list) -> bool:
        """
        궤적의 모든 상태가 유효한지 검증합니다.
        
        Args:
            states: 상태 벡터 리스트
        
        Returns:
            True if valid
        
        Raises:
            ValueError: 유효하지 않은 상태 발견 시
        """
        if not states:
            raise ValueError("Empty trajectory")
        
        for i, state in enumerate(states):
            try:
                self.extract_state(state)
            except ValueError as e:
                raise ValueError(f"Invalid state at index {i}: {e}")
        
        return True
