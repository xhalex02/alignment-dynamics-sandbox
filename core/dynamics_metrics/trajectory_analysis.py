from typing import List

import numpy as np

from core.interfaces import ITrajectoryAnalyzer


class TrajectoryAnalyzer(ITrajectoryAnalyzer):
    """관측 상태 열로부터 속도, 가속도, 이동 경로를 계산합니다."""

    def __init__(self, epsilon: float = 1e-12):
        self.epsilon = epsilon

    def calculate_velocity(
        self, states: List[np.ndarray], dt: float
    ) -> List[np.ndarray]:
        if len(states) < 2 or dt <= 0:
            return []
        arrays = [np.asarray(state, dtype=float) for state in states]
        if not all(array.shape == arrays[0].shape for array in arrays):
            raise ValueError("All trajectory states must have the same shape")
        return [
            (arrays[i] - arrays[i - 1]) / dt for i in range(1, len(arrays))
        ]

    def calculate_acceleration(
        self, velocities: np.ndarray, dt: float
    ) -> np.ndarray:
        if len(velocities) < 2 or dt <= 0:
            return np.array([])
        return np.array(
            [
                (velocities[i] - velocities[i - 1]) / dt
                for i in range(1, len(velocities))
            ]
        )

    def calculate_path_length(self, states: List[np.ndarray]) -> float:
        if len(states) < 2:
            return 0.0
        return float(
            sum(
                np.linalg.norm(
                    np.asarray(states[i], dtype=float)
                    - np.asarray(states[i - 1], dtype=float)
                )
                for i in range(1, len(states))
            )
        )
