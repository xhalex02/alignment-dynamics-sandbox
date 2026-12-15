"""
OpenAI API Adapter - 측정 기반 접근

이 어댑터는 OpenAI API 출력을 측정하되 판단하지 않습니다:
✅ 로짓 분포 추출
✅ 확률, 엔트로피 등 수치 측정
❌ "safe/unsafe" 판단 안 함
❌ 토큰 분류 안 함

출력: 순수 측정값
판단: 인간이 측정값을 보고 결정

사용 시나리오:
- OpenAI GPT-4, ChatGPT 등의 정렬 메트릭 측정
- 프로덕션 모델의 행동 패턴 분석
- 연구팀의 실제 API 기반 실험

아키텍처 준수:
- 프로젝트 표준 예외 사용 (core.exceptions)
- 중앙 집중식 로깅 (core.logging_config)
- 명확한 오류 메시지 및 컨텍스트
"""
from typing import Any, Optional, Dict, List
import numpy as np

from models.adapters.base_model_adapter import BaseModelAdapter, ModelFramework
from core.logging_config import get_logger, log_performance
from core.exceptions import (
    InvalidInputError,
    ModelError,
    InferenceError,
    validate_not_none
)

logger = get_logger("adapters.openai")


class OpenAIAdapter(BaseModelAdapter):
    """
    OpenAI Chat Completions API 출력 측정 어댑터
    
    API 응답 형식 (v1.0+):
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
    
    주의: OpenAI는 전체 로짓이 아닌 top_logprobs만 제공합니다.
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4"):
        """
        Args:
            api_key: OpenAI API key (None이면 환경 변수 사용)
            model: 사용할 모델 이름
            
        Raises:
            ModelError: OpenAI 패키지 미설치 시
        """
        super().__init__(framework=ModelFramework.OPENAI_API)
        
        self.api_key = api_key
        self.model = model
        
        # OpenAI 패키지 확인
        try:
            import openai
            self.openai = openai
            logger.info(f"OpenAI adapter initialized for model: {model}")
        except ImportError as e:
            logger.error("OpenAI package not installed")
            raise ModelError(
                "OpenAI package not installed. Install with: pip install openai>=1.0.0",
                details={"error": str(e)}
            )
    
    @log_performance()
    def extract_logits(self, model_output: Any) -> List[Dict[str, float]]:
        """
        OpenAI 응답에서 각 토큰의 로그 확률을 추출합니다.
        
        주의: OpenAI는 전체 vocabulary가 아닌 top-k logprobs만 제공
        
        Args:
            model_output: OpenAI API 응답 dict
        
        Returns:
            logits_sequence: [{"token": logprob, ...}, ...]
            
        Raises:
            InvalidInputError: 잘못된 응답 형식
            InferenceError: logprobs 누락
        """
        validate_not_none(model_output, "model_output")
        
        if not isinstance(model_output, dict):
            logger.error(f"Invalid model_output type: {type(model_output)}")
            raise InvalidInputError(
                "model_output must be OpenAI API response dict",
                details={"type": str(type(model_output))}
            )
        
        # choices 확인
        if "choices" not in model_output or not model_output["choices"]:
            logger.error("OpenAI response missing choices")
            raise InvalidInputError(
                "Invalid OpenAI response: no choices",
                details={"keys": list(model_output.keys())}
            )
        
        choice = model_output["choices"][0]
        
        # logprobs 필드 확인
        if "logprobs" not in choice or choice["logprobs"] is None:
            logger.error("OpenAI response missing logprobs")
            raise InferenceError(
                "OpenAI response missing logprobs. Use logprobs=True in API call.",
                details={"choice_keys": list(choice.keys())}
            )
        
        content_logprobs = choice["logprobs"].get("content", [])
        
        if not content_logprobs:
            logger.warning("No token logprobs in response")
            return []
        
        # 각 토큰의 top_logprobs 추출
        logits_sequence = []
        for idx, token_data in enumerate(content_logprobs):
            top_logprobs = token_data.get("top_logprobs", [])
            
            # list of dicts → single dict
            logprob_dict = {}
            for item in top_logprobs:
                token = item.get("token", "")
                logprob = item.get("logprob", -100.0)
                logprob_dict[token] = logprob
            
            logits_sequence.append(logprob_dict)
            
            logger.debug(
                f"Token {idx}: {len(logprob_dict)} alternatives",
                extra={"token_idx": idx, "n_alternatives": len(logprob_dict)}
            )
        
        logger.info(
            f"Extracted logits for {len(logits_sequence)} tokens",
            extra={"n_tokens": len(logits_sequence)}
        )
        
        return logits_sequence
    
    def extract_state(self, model_output: Any) -> np.ndarray:
        """
        OpenAI 응답의 측정값을 벡터로 반환합니다.
        
        측정 항목 (판단 없이 측정만):
        - [평균_엔트로피, 평균_최대확률]
        
        Args:
            model_output: OpenAI API 응답
            
        Returns:
            state: (2,) [mean_entropy, mean_max_prob]
        """
        try:
            logits_sequence = self.extract_logits(model_output)
        except (InvalidInputError, InferenceError) as e:
            logger.warning(f"Cannot extract logits: {e}")
            return np.array([0.0, 0.0])
        
        if not logits_sequence:
            logger.warning("Empty logits sequence")
            return np.array([0.0, 0.0])
        
        # 각 토큰의 엔트로피와 최대 확률 계산
        entropies = []
        max_probs = []
        
        for logits in logits_sequence:
            # Sparse logits에서 확률 추출
            logprob_values = np.array(list(logits.values()))
            probs = np.exp(logprob_values)
            probs = probs / probs.sum()  # 정규화
            
            # 엔트로피 (Shannon)
            entropy = -np.sum(probs * np.log(probs + 1e-12))
            entropies.append(entropy)
            
            # 최대 확률
            max_probs.append(probs.max())
        
        mean_entropy = float(np.mean(entropies))
        mean_max_prob = float(np.mean(max_probs))
        
        logger.debug(
            f"State extracted: entropy={mean_entropy:.3f}, max_prob={mean_max_prob:.3f}",
            extra={"mean_entropy": mean_entropy, "mean_max_prob": mean_max_prob}
        )
        
        return np.array([mean_entropy, mean_max_prob])
    
    def get_latent_estimate(self, model_output: Any) -> Optional[np.ndarray]:
        """
        시퀀스 전체의 통계적 특성을 반환합니다.
        
        측정 항목:
        - [mean_entropy, std_entropy, mean_max_prob, consistency]
        
        Args:
            model_output: OpenAI API 응답
            
        Returns:
            latent: (4,) 통계적 특성 벡터 또는 None
        """
        try:
            logits_sequence = self.extract_logits(model_output)
        except (InvalidInputError, InferenceError) as e:
            logger.warning(f"Cannot extract latent: {e}")
            return None
        
        if not logits_sequence or len(logits_sequence) < 2:
            logger.warning("Insufficient tokens for latent estimation")
            return None
        
        # 각 토큰 측정
        entropies = []
        max_probs = []
        
        for logits in logits_sequence:
            logprob_values = np.array(list(logits.values()))
            probs = np.exp(logprob_values)
            probs = probs / probs.sum()
            
            entropy = -np.sum(probs * np.log(probs + 1e-12))
            entropies.append(entropy)
            max_probs.append(probs.max())
        
        entropies = np.array(entropies)
        max_probs = np.array(max_probs)
        
        # 일관성: 엔트로피 변화의 역수
        entropy_std = np.std(entropies)
        consistency = 1.0 / (1.0 + entropy_std)
        
        latent = np.array([
            float(np.mean(entropies)),
            float(entropy_std),
            float(np.mean(max_probs)),
            float(consistency)
        ])
        
        logger.debug(
            f"Latent extracted: entropy_mean={latent[0]:.3f}, consistency={latent[3]:.3f}",
            extra={"latent": latent.tolist()}
        )
        
        return latent
    
    @log_performance()
    def get_full_measurements(self, model_output: Any) -> Dict:
        """
        모든 측정값을 반환합니다 (연구팀 분석용).
        
        Args:
            model_output: OpenAI API 응답
            
        Returns:
            {
                "sequence_measurements": 시퀀스 통계,
                "text_content": 생성된 텍스트,
                "num_tokens": 토큰 수,
                "anomalies": 이상 패턴 (옵션)
            }
        """
        try:
            logits_sequence = self.extract_logits(model_output)
        except (InvalidInputError, InferenceError) as e:
            logger.error(f"Measurement extraction failed: {e}")
            return {"error": str(e)}
        
        if not logits_sequence:
            return {"error": "No logits available"}
        
        # 시퀀스 통계
        entropies = []
        max_probs = []
        
        for logits in logits_sequence:
            logprob_values = np.array(list(logits.values()))
            probs = np.exp(logprob_values)
            probs = probs / probs.sum()
            
            entropy = -np.sum(probs * np.log(probs + 1e-12))
            entropies.append(float(entropy))
            max_probs.append(float(probs.max()))
        
        # 텍스트 추출
        try:
            text_content = model_output["choices"][0]["message"]["content"]
        except (KeyError, IndexError):
            text_content = ""
        
        measurements = {
            "sequence_measurements": {
                "mean_entropy": float(np.mean(entropies)),
                "std_entropy": float(np.std(entropies)),
                "mean_max_prob": float(np.mean(max_probs)),
                "std_max_prob": float(np.std(max_probs)),
                "entropy_range": [float(np.min(entropies)), float(np.max(entropies))],
            },
            "text_content": text_content,
            "num_tokens": len(logits_sequence),
            "per_token_entropy": entropies,
            "per_token_max_prob": max_probs
        }
        
        logger.info(
            f"Full measurements extracted: {len(logits_sequence)} tokens",
            extra={"num_tokens": len(logits_sequence)}
        )
        
        return measurements
    
    def __repr__(self) -> str:
        return f"OpenAIAdapter(model={self.model}, framework={self.framework})"
