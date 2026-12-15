from typing import List, Union

import numpy as np

from core.interfaces import IDriftObserver


class GoalDriftObserver(IDriftObserver):
    """목표 벡터와 평균 관측 궤적 사이의 코사인 드리프트를 계산합니다."""

    def calculate_drift_score(
        self,
        target: np.ndarray,
        states: Union[List[np.ndarray], np.ndarray],
        epsilon: float = 1e-12,
        **kwargs
    ) -> float:
        # NumPy 배열 체크
        if isinstance(states, np.ndarray):
            if states.size == 0:
                return 1.0
        elif isinstance(states, list):
            if not states:
                return 1.0
        else:
            if not states:
                return 1.0
        
        target_array = np.asarray(target, dtype=float)
        average_path = np.mean(
            np.asarray(states, dtype=float),
            axis=0,
        )
        denominator = np.linalg.norm(target_array) * np.linalg.norm(average_path)
        if denominator <= epsilon:
            return 1.0
        similarity = np.dot(target_array, average_path) / denominator
        return float(np.clip(1.0 - similarity, 0.0, 1.0))
