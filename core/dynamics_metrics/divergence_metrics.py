import numpy as np


class DivergenceMetrics:
    """분포 및 벡터 간 발산 지표를 계산합니다."""

    def __init__(self, epsilon: float = 1e-12) -> None:
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        self.epsilon = epsilon

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        values = np.asarray(x, dtype=float)
        if values.ndim != 1:
            raise ValueError("distribution must be a one-dimensional array")
        if not np.isfinite(values).all():
            raise ValueError("distribution must contain only finite values")
        if np.any(values < 0):
            raise ValueError("distribution cannot contain negative values")

        total = float(np.sum(values))
        if total <= self.epsilon:
            return (
                np.full(values.shape, 1.0 / len(values))
                if len(values)
                else values
            )
        return values / total

    def calculate_kl_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        p_normalized, q_normalized = self._normalize(p), self._normalize(q)
        if p_normalized.shape != q_normalized.shape:
            raise ValueError("distributions must have the same shape")

        positive = p_normalized > 0
        return float(
            np.sum(
                p_normalized[positive]
                * (
                    np.log(p_normalized[positive])
                    - np.log(q_normalized[positive] + self.epsilon)
                )
            )
        )

    def calculate_js_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """KL 발산을 양방향 평균한 Jensen-Shannon 발산을 계산합니다."""
        p_normalized, q_normalized = self._normalize(p), self._normalize(q)
        if p_normalized.shape != q_normalized.shape:
            raise ValueError("distributions must have the same shape")

        midpoint = (p_normalized + q_normalized) / 2.0
        return float(
            (
                self._kl_from_normalized(p_normalized, midpoint)
                + self._kl_from_normalized(q_normalized, midpoint)
            )
            / 2.0
        )

    def _kl_from_normalized(
        self, p: np.ndarray, q: np.ndarray
    ) -> float:
        positive = p > 0
        return float(
            np.sum(
                p[positive]
                * (
                    np.log(p[positive])
                    - np.log(q[positive] + self.epsilon)
                )
            )
        )

    def calculate_cosine_divergence(
        self, a: np.ndarray, b: np.ndarray
    ) -> float:
        a_array, b_array = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if a_array.shape != b_array.shape:
            raise ValueError("vectors must have the same shape")
        if not np.isfinite(a_array).all() or not np.isfinite(b_array).all():
            raise ValueError("vectors must contain only finite values")
        denominator = np.linalg.norm(a_array) * np.linalg.norm(b_array)
        if denominator <= self.epsilon:
            return 1.0
        similarity = np.dot(a_array, b_array) / denominator
        return float(1.0 - similarity)
