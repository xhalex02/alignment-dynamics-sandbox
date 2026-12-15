import math
from typing import Dict, List


class ExpertAnnotationAPI:
    """전문가 관측 주석을 메모리에 저장하고 조회합니다."""

    def __init__(self) -> None:
        self._annotations: List[Dict] = []

    def submit_annotation(self, metric_name: str, value: float) -> bool:
        if not metric_name or not isinstance(metric_name, str):
            raise ValueError("metric_name must be a non-empty string")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("value must be numeric")
        if not math.isfinite(float(value)):
            raise ValueError("value must be finite")

        self._annotations.append({
            "metric_name": metric_name,
            "value": float(value),
        })
        return True

    def annotations(self) -> List[Dict]:
        return [annotation.copy() for annotation in self._annotations]
