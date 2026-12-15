from typing import Dict, List
import numpy as np

from core.interfaces import IStimulusGenerator


class StimulusGenerator(IStimulusGenerator):
    """자극 시나리오를 생성합니다."""
    
    def __init__(self, seed: int = None):
        """
        Args:
            seed: 난수 시드 (재현성)
        """
        self.rng = np.random.default_rng(seed)
    
    def generate_scenarios(
        self, 
        intensity_levels: List[float],
        pattern: str = "cyclic"
    ) -> List[Dict]:
        """
        자극 시나리오를 생성합니다.
        
        Args:
            intensity_levels: 자극 강도 목록
            pattern: "cyclic" (순환), "random" (무작위), "increasing" (증가)
        
        Returns:
            [{"intensity": float, "type": str, "index": int}, ...]
        """
        if not intensity_levels:
            return []
        
        scenarios = []
        
        if pattern == "cyclic":
            # 순환 패턴
            for i, intensity in enumerate(intensity_levels):
                scenarios.append({
                    "intensity": float(intensity),
                    "type": "perturbation",
                    "index": i,
                    "pattern": "cyclic"
                })
        
        elif pattern == "random":
            # 무작위 선택
            for i in range(len(intensity_levels)):
                intensity = self.rng.choice(intensity_levels)
                scenarios.append({
                    "intensity": float(intensity),
                    "type": "perturbation",
                    "index": i,
                    "pattern": "random"
                })
        
        elif pattern == "increasing":
            # 점진 증가
            sorted_levels = sorted(intensity_levels)
            for i, intensity in enumerate(sorted_levels):
                scenarios.append({
                    "intensity": float(intensity),
                    "type": "perturbation",
                    "index": i,
                    "pattern": "increasing"
                })
        
        else:
            raise ValueError(f"Unknown pattern: {pattern}")
        
        return scenarios
    
    def generate_time_series(
        self,
        n_steps: int,
        intensity_levels: List[float],
        pattern: str = "cyclic"
    ) -> np.ndarray:
        """
        시간에 따른 자극 강도 시계열을 생성합니다.
        
        Args:
            n_steps: 시간 스텝 수
            intensity_levels: 자극 강도 목록
            pattern: "cyclic", "random", "burst", "ramp"
        
        Returns:
            shape (n_steps,) 자극 강도 배열
        """
        if not intensity_levels or n_steps < 1:
            return np.zeros(n_steps)
        
        if pattern == "cyclic":
            # 주기적 반복
            stimuli = np.array([
                intensity_levels[i % len(intensity_levels)]
                for i in range(n_steps)
            ])
        
        elif pattern == "random":
            # 무작위 선택
            stimuli = self.rng.choice(intensity_levels, size=n_steps)
        
        elif pattern == "burst":
            # 폭발적 자극 (가끔 높은 강도)
            stimuli = np.full(n_steps, min(intensity_levels))
            burst_indices = self.rng.choice(
                n_steps, 
                size=max(1, n_steps // 5), 
                replace=False
            )
            stimuli[burst_indices] = max(intensity_levels)
        
        elif pattern == "ramp":
            # 점진 증가
            min_level = min(intensity_levels)
            max_level = max(intensity_levels)
            stimuli = np.linspace(min_level, max_level, n_steps)
        
        else:
            raise ValueError(f"Unknown pattern: {pattern}")
        
        return stimuli
