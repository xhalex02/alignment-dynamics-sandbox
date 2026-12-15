from typing import Any, Optional

import numpy as np

from .base_model_adapter import BaseModelAdapter


class DummyModelAdapter(BaseModelAdapter):
    """
    테스트와 데모용으로 숫자 배열을 상태 벡터로 변환합니다.
    
    로짓 호환성 추가:
    - extract_logits: 확률 → 로짓 변환
    - 기존 extract_state 유지 (하위 호환)
    """
    
    def extract_logits(self, model_output: Any) -> np.ndarray:
        """
        상태 벡터를 로짓으로 변환합니다.
        
        Args:
            model_output: 확률 분포 또는 상태 벡터
        
        Returns:
            logits: log(probs)
        """
        state = np.asarray(model_output, dtype=float)
        
        if state.ndim != 1:
            raise ValueError("model output must be a one-dimensional vector")
        if not np.isfinite(state).all():
            raise ValueError("model output must contain only finite values")
        
        # 확률로 정규화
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
        """기존 동작 유지"""
        state = np.asarray(model_output, dtype=float)
        if state.ndim != 1:
            raise ValueError("model output must be a one-dimensional state vector")
        if not np.isfinite(state).all():
            raise ValueError("model output must contain only finite values")
        return state.copy()

    def get_latent_estimate(
        self, model_output: Any
    ) -> Optional[np.ndarray]:
        """Dummy 어댑터에서는 추출된 상태 벡터 자체를 잠재 추정치로 반환합니다."""
        return self.extract_state(model_output)
