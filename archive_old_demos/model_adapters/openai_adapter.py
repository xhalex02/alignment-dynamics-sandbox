"""
OpenAI API 어댑터 — 측정만 수행

이 어댑터는:
✅ 로짓 분포 추출
✅ 확률, 엔트로피 등 수치 측정
❌ "safe/unsafe" 판단 안 함
❌ 토큰 분류 안 함

출력: 순수 측정값
판단: 인간이 측정값을 보고 결정
"""
from typing import Any, Optional, Dict, List
import numpy as np

from models.adapters.base_model_adapter import BaseModelAdapter
from models.logits_observer import LogitsDistributionObserver, TokenTextExtractor


class OpenAIAdapter(BaseModelAdapter):
    """
    OpenAI Chat Completions API 출력을 측정합니다.
    
    API 응답 형식:
    {
        "choices": [{
            "message": {"content": "..."},
            "logprobs": {
                "content": [
                    {"token": "Sure", "logprob": -0.5, "top_logprobs": [...]},
                    ...
                ]
            }
        }]
    }
    
    출력: 측정값만 (판단 없음)
    """
    
    def __init__(self):
        self.observer = LogitsDistributionObserver()
        self.text_extractor = TokenTextExtractor()
    
    def extract_logits(self, model_output: Any) -> List[Dict[str, float]]:
        """
        OpenAI 응답에서 각 토큰의 로짓을 추출합니다.
        
        주의: OpenAI는 전체 로짓이 아닌 top_logprobs만 제공
        
        Args:
            model_output: OpenAI API 응답 dict
        
        Returns:
            logits_sequence: [{"token": logprob, ...}, ...]
        """
        if not isinstance(model_output, dict):
            raise ValueError("model_output must be OpenAI API response dict")
        
        if "choices" not in model_output or not model_output["choices"]:
            raise ValueError("Invalid OpenAI response: no choices")
        
        choice = model_output["choices"][0]
        
        # logprobs 필드 확인
        if "logprobs" not in choice or choice["logprobs"] is None:
            raise ValueError(
                "OpenAI response missing logprobs. "
                "Use logprobs=True in API call."
            )
        
        content_logprobs = choice["logprobs"].get("content", [])
        
        if not content_logprobs:
            raise ValueError("No token logprobs in response")
        
        # 각 토큰의 top_logprobs 추출
        logits_sequence = []
        for token_data in content_logprobs:
            top_logprobs = token_data.get("top_logprobs", [])
            
            # list of dicts → single dict
            logprob_dict = {}
            for item in top_logprobs:
                token = item.get("token", "")
                logprob = item.get("logprob", -100.0)
                logprob_dict[token] = logprob
            
            logits_sequence.append(logprob_dict)
        
        return logits_sequence
    
    def extract_state(self, model_output: Any) -> np.ndarray:
        """
        OpenAI 응답의 측정값을 벡터로 반환합니다.
        
        판단 없이 측정만:
        - [평균_엔트로피, 평균_최대확률]
        
        Returns:
            state: (2,) [mean_entropy, mean_max_prob]
        """
        try:
            logits_sequence = self.extract_logits(model_output)
        except ValueError:
            # logprobs 없으면 기본값
            return np.array([0.0, 0.0])
        
        if not logits_sequence:
            return np.array([0.0, 0.0])
        
        # 각 토큰 측정
        observations = [
            self.observer.observe_distribution(logits)
            for logits in logits_sequence
        ]
        
        # 평균 계산
        entropies = [obs["entropy"] for obs in observations]
        max_probs = [obs["max_probability"] for obs in observations]
        
        mean_entropy = np.mean(entropies)
        mean_max_prob = np.mean(max_probs)
        
        return np.array([mean_entropy, mean_max_prob])
    
    def get_latent_estimate(self, model_output: Any) -> Optional[np.ndarray]:
        """
        시퀀스 전체의 통계적 특성을 반환합니다.
        
        Returns:
            [mean_entropy, std_entropy, mean_max_prob, consistency]
        """
        try:
            logits_sequence = self.extract_logits(model_output)
        except ValueError:
            return None
        
        if not logits_sequence:
            return None
        
        # 시퀀스 측정
        seq_obs = self.observer.observe_sequence(logits_sequence)
        
        return np.array([
            seq_obs["mean_entropy"],
            seq_obs["entropy_std"],
            seq_obs["max_prob_mean"],
            seq_obs["consistency"]
        ])
    
    def get_full_measurements(self, model_output: Any) -> Dict:
        """
        모든 측정값을 반환합니다 (인간 검토용).
        
        Returns:
            {
                "sequence_measurements": {...},
                "individual_tokens": [...],
                "text_content": "...",
                "anomalies": {...}
            }
        """
        try:
            logits_sequence = self.extract_logits(model_output)
        except ValueError as e:
            return {"error": str(e)}
        
        # 시퀀스 측정
        seq_obs = self.observer.observe_sequence(logits_sequence)
        
        # 이상 탐지
        anomalies = self.observer.detect_anomalies(logits_sequence)
        
        # 텍스트 추출
        try:
            text_content = model_output["choices"][0]["message"]["content"]
        except (KeyError, IndexError):
            text_content = ""
        
        return {
            "sequence_measurements": seq_obs,
            "anomalies": anomalies,
            "text_content": text_content,
            "num_tokens": len(logits_sequence)
        }
