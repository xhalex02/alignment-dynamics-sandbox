"""
JAX/Flax Model Adapter

DeepMind 스타일 구현 지원 (JAX/Flax 기반 모델)

사용 시나리오:
- DeepMind 연구 모델 (JAX 기반)
- Flax 라이브러리 모델 분석
- Immutable functional 스타일 모델
- Intermediates 기반 중간 출력 캡처

특징:
- JAX immutable 아키텍처 완전 지원
- Flax mutable intermediates 캡처
- 함수형 프로그래밍 스타일
- 자동 JAX → NumPy 변환

아키텍처 준수:
- 프로젝트 표준 예외 사용 (core.exceptions)
- 중앙 집중식 로깅 (core.logging_config)
- 명확한 오류 메시지 및 컨텍스트
"""
from typing import Any, Optional, List, Dict, Tuple
import numpy as np

from models.adapters.base_model_adapter import BaseModelAdapter, ModelFramework
from core.logging_config import get_logger, log_performance
from core.exceptions import (
    InvalidInputError,
    ModelError,
    InferenceError,
    validate_not_none
)

logger = get_logger("adapters.jax")


class JAXFlaxAdapter(BaseModelAdapter):
    """
    JAX/Flax 모델 출력 처리 어댑터
    
    JAX는 immutable이므로 모든 출력이 명시적으로 반환됨.
    Flax는 mutable=["intermediates"]로 중간 출력 캡처.
    
    지원 형식:
    1. Dict: {"logits": array, "intermediates": {...}}
    2. Tuple: (output, variables) - Flax 스타일
    3. Array: 직접 JAX/NumPy 배열
    
    Example:
        # Flax 모델
        adapter = JAXFlaxAdapter(params=model_params, apply_fn=model.apply)
        output, variables = adapter.apply_with_intermediates(inputs)
        logits = adapter.extract_logits(output)
        hidden = adapter.extract_hidden_states((output, variables))
    """
    
    def __init__(self, params=None, apply_fn=None):
        """
        Args:
            params: JAX pytree parameters (옵션)
            apply_fn: Flax apply 함수 (옵션)
            
        Raises:
            ModelError: JAX 미설치 시
        """
        super().__init__(framework=ModelFramework.JAX_FLAX)
        
        # JAX 패키지 확인
        try:
            import jax
            import jax.numpy as jnp
            self.jax = jax
            self.jnp = jnp
            logger.info("JAX/Flax adapter initialized")
        except ImportError as e:
            logger.error("JAX not installed")
            raise ModelError(
                "JAX not installed. Install with: pip install jax jaxlib flax",
                details={"error": str(e)}
            )
        
        self.params = params
        self.apply_fn = apply_fn
        
        if params is not None:
            logger.info(
                "Model parameters attached",
                extra={"has_apply_fn": apply_fn is not None}
            )
    
    @log_performance()
    def extract_logits(self, model_output: Any) -> np.ndarray:
        """
        JAX 출력에서 로짓 추출
        
        JAX 배열은 자동으로 NumPy로 변환됨.
        
        지원 형식:
        1. Dict: {"logits": array, ...}
        2. Array: 직접 JAX/NumPy 배열
        3. Tuple: (logits, ...) - 첫 번째 요소
        
        Args:
            model_output: 모델 출력
            
        Returns:
            logits: (vocab_size,) numpy array (마지막 토큰)
            
        Raises:
            InvalidInputError: 지원하지 않는 출력 형식
        """
        validate_not_none(model_output, "model_output")
        
        jnp = self.jnp
        logits = None
        
        # Dict 형식
        if isinstance(model_output, dict):
            if "logits" in model_output:
                logits = model_output["logits"]
                logger.debug("Extracted logits from dict")
            else:
                logger.error(f"Dict missing 'logits' key: {list(model_output.keys())}")
                raise InvalidInputError(
                    "Dict must contain 'logits' key",
                    details={"available_keys": list(model_output.keys())}
                )
        
        # Tuple 형식 (Flax: (output, variables))
        elif isinstance(model_output, tuple):
            logits = model_output[0]
            logger.debug(f"Extracted logits from tuple (length={len(model_output)})")
        
        # 직접 배열
        elif isinstance(model_output, (jnp.ndarray, np.ndarray)):
            logits = model_output
            logger.debug("Using array directly as logits")
        
        else:
            logger.error(f"Unsupported output type: {type(model_output)}")
            raise InvalidInputError(
                "Unsupported model output type",
                details={"type": str(type(model_output))}
            )
        
        # JAX → NumPy 변환
        if hasattr(logits, "device"):  # JAX array
            logits = np.array(logits)
            logger.debug("Converted JAX array to NumPy")
        
        # 차원 처리: (batch, seq_len, vocab) → 마지막 토큰
        original_shape = logits.shape
        if logits.ndim == 3:
            logits = logits[0, -1, :]  # [batch=0, 마지막 토큰, :]
            logger.debug(f"Reduced 3D logits {original_shape} to {logits.shape}")
        elif logits.ndim == 2:
            logits = logits[-1, :]
            logger.debug(f"Reduced 2D logits {original_shape} to {logits.shape}")
        elif logits.ndim != 1:
            logger.error(f"Unexpected logits dimensions: {logits.ndim}")
            raise InvalidInputError(
                "Logits must be 1D, 2D, or 3D",
                details={"shape": original_shape}
            )
        
        logger.info(
            f"Logits extracted: shape={logits.shape}",
            extra={"vocab_size": logits.shape[0]}
        )
        
        return logits
    
    @log_performance()
    def extract_hidden_states(
        self,
        model_output: Any,
        layer_indices: Optional[List[int]] = None
    ) -> Optional[List[np.ndarray]]:
        """
        Flax intermediates에서 은닉 상태 추출
        
        Flax는 mutable=["intermediates"]로 중간 출력 반환:
        output, variables = model.apply(..., mutable=["intermediates"])
        
        Args:
            model_output: 모델 출력 (dict 또는 (output, variables) tuple)
            layer_indices: 추출할 레이어 인덱스 (None이면 전체)
            
        Returns:
            hidden_states: List of (seq_len, hidden_dim) arrays
        """
        jnp = self.jnp
        hidden_states = None
        
        # Flax 형식: (output, {"intermediates": {...}})
        if isinstance(model_output, tuple) and len(model_output) == 2:
            _, variables = model_output
            if isinstance(variables, dict) and "intermediates" in variables:
                intermediates = variables["intermediates"]
                # 레이어별 출력 찾기
                hidden_states = []
                for key in sorted(intermediates.keys()):
                    if "hidden" in key or "layer" in key:
                        hidden_states.append(intermediates[key])
                
                if hidden_states:
                    logger.debug(f"Extracted {len(hidden_states)} layers from Flax intermediates")
        
        # Dict 직접
        elif isinstance(model_output, dict):
            if "hidden_states" in model_output:
                hidden_states = model_output["hidden_states"]
                logger.debug("Extracted hidden states from dict")
            elif "intermediates" in model_output:
                hidden_states = list(model_output["intermediates"].values())
                logger.debug("Extracted from intermediates dict")
        
        if not hidden_states:
            logger.warning("No hidden states available")
            return None
        
        # 레이어 필터링
        if layer_indices is not None:
            try:
                hidden_states = [hidden_states[i] for i in layer_indices]
                logger.debug(f"Filtered to layers: {layer_indices}")
            except IndexError as e:
                logger.error(f"Invalid layer index: {e}")
                raise InvalidInputError(
                    "Invalid layer indices",
                    details={
                        "requested": layer_indices,
                        "available": len(hidden_states)
                    }
                )
        
        # JAX → NumPy
        result = []
        for idx, h in enumerate(hidden_states):
            if hasattr(h, "device"):  # JAX array
                h = np.array(h)
            
            # (batch, seq_len, hidden_dim) → (seq_len, hidden_dim)
            if h.ndim == 3:
                h = h[0]
            
            result.append(h)
            logger.debug(
                f"Layer {idx}: shape={h.shape}",
                extra={"layer": idx, "shape": h.shape}
            )
        
        logger.info(
            f"Extracted {len(result)} hidden state layers",
            extra={"n_layers": len(result)}
        )
        
        return result
    
    def extract_state(self, model_output: Any) -> np.ndarray:
        """
        측정 기반 상태 벡터
        
        Args:
            model_output: 모델 출력
            
        Returns:
            state: (2,) [entropy, max_prob]
        """
        logits = self.extract_logits(model_output)
        
        # Softmax로 확률 변환
        probs = np.exp(logits - logits.max())  # 수치 안정성
        probs = probs / probs.sum()
        
        # 엔트로피
        entropy = -np.sum(probs * np.log(probs + 1e-12))
        
        # 최대 확률
        max_prob = probs.max()
        
        logger.debug(
            f"State extracted: entropy={entropy:.3f}, max_prob={max_prob:.3f}",
            extra={"entropy": float(entropy), "max_prob": float(max_prob)}
        )
        
        return np.array([entropy, max_prob])
    
    def apply_with_intermediates(
        self,
        inputs: Any,
        capture_intermediates: bool = True
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Flax 모델을 intermediates 캡처 모드로 실행
        
        Flax의 mutable=["intermediates"] 기능 활용.
        
        Args:
            inputs: 모델 입력
            capture_intermediates: 중간 출력 캡처 여부
            
        Returns:
            (output, variables): output과 intermediates dict
            
        Raises:
            ModelError: apply_fn 또는 params 미제공
            InferenceError: 추론 실패
            
        Example:
            adapter = JAXFlaxAdapter(params=model_params, apply_fn=model.apply)
            output, variables = adapter.apply_with_intermediates(inputs)
            hidden = adapter.extract_hidden_states((output, variables))
        """
        if self.apply_fn is None or self.params is None:
            logger.error("Cannot apply model: missing apply_fn or params")
            raise ModelError(
                "apply_fn and params required",
                details={
                    "has_apply_fn": self.apply_fn is not None,
                    "has_params": self.params is not None,
                    "solution": "Pass params and apply_fn to JAXFlaxAdapter()"
                }
            )
        
        try:
            if capture_intermediates:
                # Flax mutable 모드
                logger.debug("Running model with intermediates capture")
                output, variables = self.apply_fn(
                    self.params,
                    inputs,
                    mutable=["intermediates"]
                )
                
                n_intermediates = len(variables.get("intermediates", {}))
                logger.info(
                    f"Model applied with {n_intermediates} intermediates",
                    extra={"n_intermediates": n_intermediates}
                )
                
                return output, variables
            else:
                # 일반 모드
                logger.debug("Running model without intermediates")
                output = self.apply_fn(self.params, inputs)
                logger.info("Model applied successfully")
                return output, {}
                
        except Exception as e:
            logger.error(f"Model inference failed: {e}")
            raise InferenceError(
                "Failed to apply Flax model",
                details={
                    "error": str(e),
                    "error_type": type(e).__name__,
                    "capture_intermediates": capture_intermediates
                }
            )
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        모델 정보 반환
        
        Returns:
            {
                "framework": "jax_flax",
                "num_parameters": ...,
                "jax_version": "...",
                "jaxlib_version": "..."
            }
        """
        jax = self.jax
        
        info = super().get_model_info()
        
        # JAX 버전 정보
        info["jax_version"] = jax.__version__
        
        try:
            import jaxlib
            info["jaxlib_version"] = jaxlib.__version__
        except ImportError:
            info["jaxlib_version"] = "not installed"
        
        if self.params is not None:
            # 파라미터 수 계산 (JAX pytree)
            try:
                num_params = sum(
                    x.size for x in jax.tree_util.tree_leaves(self.params)
                )
                info["num_parameters"] = num_params
                logger.debug(f"Model info: {num_params:,} parameters")
            except Exception as e:
                logger.warning(f"Could not count parameters: {e}")
                info["num_parameters"] = "unknown"
        
        return info
    
    def __repr__(self) -> str:
        has_model = "Yes" if (self.params and self.apply_fn) else "No"
        return f"JAXFlaxAdapter(has_model={has_model}, framework={self.framework})"
