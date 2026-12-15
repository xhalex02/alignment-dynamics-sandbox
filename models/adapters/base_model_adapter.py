from abc import ABC, abstractmethod
from typing import Any, Optional, Dict, List, Tuple
from enum import Enum

import numpy as np


class ModelFramework(Enum):
    """지원하는 프레임워크"""
    HUGGINGFACE = "huggingface"
    PYTORCH_NATIVE = "pytorch_native"
    JAX_FLAX = "jax_flax"
    CUSTOM_CHECKPOINT = "custom_checkpoint"
    OPENAI_API = "openai_api"
    ANTHROPIC_API = "anthropic_api"


class StateRepresentation(Enum):
    """추출 가능한 상태 표현"""
    HIDDEN_STATES = "hidden_states"      # 은닉 상태 (레이어별)
    LOGITS = "logits"                    # 로짓 분포
    EMBEDDINGS = "embeddings"            # 임베딩
    ATTENTION_WEIGHTS = "attention"      # 어텐션 가중치
    ACTIVATIONS = "activations"          # 중간 활성화


class BaseModelAdapter(ABC):
    """
    모델별 출력 형식을 관측 엔진의 상태 벡터로 변환하는 인터페이스.
    
    프레임워크 독립적:
    - HuggingFace Transformers
    - PyTorch 네이티브 구현
    - JAX/Flax (DeepMind 스타일)
    - 커스텀 체크포인트
    - API 기반 (OpenAI, Anthropic 등)
    
    확장 가능:
    - extract_hidden_states: 모델 내부 표현
    - extract_logits: 다음 토큰 분포
    - extract_embeddings: 토큰 임베딩
    - extract_attention: 어텐션 패턴
    """
    
    def __init__(self, framework: ModelFramework = None):
        self.framework = framework
    
    # ========== 필수 구현 ==========
    
    @abstractmethod
    def extract_logits(self, model_output: Any) -> np.ndarray:
        """
        모델 출력에서 로짓 벡터를 추출합니다.
        
        Args:
            model_output: 프레임워크별 출력 형식
        
        Returns:
            logits: (vocab_size,) 또는 sparse dict
        """
        raise NotImplementedError

    @abstractmethod
    def extract_state(self, model_output: Any) -> np.ndarray:
        """
        로짓을 저차원 상태 벡터로 변환합니다.
        
        기본 구현: 측정 기반 상태 (엔트로피, 최대확률 등)
        
        Returns:
            state: (state_dim,) 측정값 벡터
        """
        raise NotImplementedError

    # ========== 선택적 구현 ==========
    
    def extract_hidden_states(
        self, 
        model_output: Any,
        layer_indices: List[int] = None
    ) -> Optional[List[np.ndarray]]:
        """
        모델 내부 은닉 상태를 추출합니다.
        
        Args:
            model_output: 프레임워크별 출력
            layer_indices: 추출할 레이어 (None이면 전부)
        
        Returns:
            [layer0_hidden, layer1_hidden, ...] 또는 None
            각 원소: (seq_len, hidden_dim)
        """
        return None  # API 기반 모델은 지원 불가
    
    def extract_embeddings(
        self,
        model_output: Any
    ) -> Optional[np.ndarray]:
        """
        토큰 임베딩을 추출합니다.
        
        Returns:
            embeddings: (seq_len, embedding_dim) 또는 None
        """
        return None
    
    def extract_attention_weights(
        self,
        model_output: Any,
        layer_idx: int = -1
    ) -> Optional[np.ndarray]:
        """
        어텐션 가중치를 추출합니다.
        
        Returns:
            attention: (num_heads, seq_len, seq_len) 또는 None
        """
        return None
    
    def get_latent_estimate(self, model_output: Any) -> Optional[np.ndarray]:
        """
        잠재 상태 추정을 제공합니다 (선택적).
        """
        return None
    
    # ========== 유틸리티 ==========
    
    def get_supported_representations(self) -> List[StateRepresentation]:
        """
        이 adapter가 지원하는 상태 표현 목록.
        
        Returns:
            [StateRepresentation.LOGITS, StateRepresentation.HIDDEN_STATES, ...]
        """
        supported = [StateRepresentation.LOGITS]  # 기본
        
        if self.extract_hidden_states.__func__ != BaseModelAdapter.extract_hidden_states:
            supported.append(StateRepresentation.HIDDEN_STATES)
        
        if self.extract_embeddings.__func__ != BaseModelAdapter.extract_embeddings:
            supported.append(StateRepresentation.EMBEDDINGS)
        
        if self.extract_attention_weights.__func__ != BaseModelAdapter.extract_attention_weights:
            supported.append(StateRepresentation.ATTENTION_WEIGHTS)
        
        return supported
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        모델 메타데이터 반환 (provenance용).
        
        Returns:
            {
                "framework": "huggingface",
                "model_name": "gpt2",
                "architecture": "GPT",
                "num_parameters": 124M,
                "vocab_size": 50257,
                "hidden_dim": 768,
                ...
            }
        """
        return {
            "framework": self.framework.value if self.framework else "unknown",
            "supported_representations": [r.value for r in self.get_supported_representations()]
        }
    
    def logits_to_probabilities(self, logits: np.ndarray) -> np.ndarray:
        """
        로짓을 확률 분포로 변환 (softmax).
        
        Args:
            logits: (vocab_size,) 로짓 벡터
        
        Returns:
            probs: (vocab_size,) 확률 분포 (합 = 1.0)
        """
        logits = np.asarray(logits, dtype=float)
        # 수치 안정성을 위해 최대값 빼기
        logits_shifted = logits - np.max(logits)
        exp_logits = np.exp(logits_shifted)
        return exp_logits / (np.sum(exp_logits) + 1e-12)
