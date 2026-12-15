"""
PyTorch Native Model Adapter

HuggingFace가 아닌 순수 PyTorch 모델 지원
(DeepMind, Anthropic, OpenAI 등의 독자 구현 모델)

사용 시나리오:
- 커스텀 PyTorch 모델의 정렬 메트릭 측정
- 연구팀의 독자 구현 모델 분석
- Hidden states 캡처를 통한 내부 표현 분석

특징:
- Forward hook 기반 중간 출력 캡처
- 다양한 출력 형식 지원 (dict, tuple, tensor)
- 메모리 효율적 구현

아키텍처 준수:
- 프로젝트 표준 예외 사용 (core.exceptions)
- 중앙 집중식 로깅 (core.logging_config)
- 명확한 오류 메시지 및 컨텍스트
"""
from typing import Any, Optional, List, Dict
import numpy as np

from models.adapters.base_model_adapter import BaseModelAdapter, ModelFramework
from core.logging_config import get_logger, log_performance
from core.exceptions import (
    InvalidInputError,
    ModelError,
    InferenceError,
    validate_not_none
)

logger = get_logger("adapters.pytorch")


class PyTorchNativeAdapter(BaseModelAdapter):
    """
    순수 PyTorch nn.Module 출력 처리 어댑터
    
    지원 형식:
    1. Dict: {"logits": tensor, "hidden_states": [...], ...}
    2. Tuple: (logits, hidden_states, ...)
    3. Tensor: 직접 로짓 텐서
    
    Hidden states 캡처:
    - Forward hook 등록
    - 자동 메모리 관리
    - 레이어별 선택적 추출
    """
    
    def __init__(self, model=None):
        """
        Args:
            model: PyTorch nn.Module 인스턴스 (옵션)
            
        Raises:
            ModelError: PyTorch 미설치 시
        """
        super().__init__(framework=ModelFramework.PYTORCH_NATIVE)
        
        # PyTorch 패키지 확인
        try:
            import torch
            self.torch = torch
            logger.info("PyTorch adapter initialized")
        except ImportError as e:
            logger.error("PyTorch not installed")
            raise ModelError(
                "PyTorch not installed. Install with: pip install torch",
                details={"error": str(e)}
            )
        
        self.model = model
        self._hooks = []
        self._captured_states = {}
        
        if model is not None:
            logger.info(
                f"Model attached: {model.__class__.__name__}",
                extra={"model_class": model.__class__.__name__}
            )
    
    @log_performance()
    def extract_logits(self, model_output: Any) -> np.ndarray:
        """
        PyTorch 출력에서 로짓 추출
        
        지원 형식:
        1. Dict: {"logits": tensor, ...}
        2. Tuple: (logits, ...)
        3. Tensor: 직접 로짓
        
        Args:
            model_output: 모델 출력
            
        Returns:
            logits: (vocab_size,) numpy array (마지막 토큰)
            
        Raises:
            InvalidInputError: 지원하지 않는 출력 형식
        """
        validate_not_none(model_output, "model_output")
        
        torch = self.torch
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
        
        # Tuple 형식 (첫 번째가 로짓)
        elif isinstance(model_output, tuple):
            logits = model_output[0]
            logger.debug(f"Extracted logits from tuple (length={len(model_output)})")
        
        # Tensor 직접
        elif isinstance(model_output, torch.Tensor):
            logits = model_output
            logger.debug("Using tensor directly as logits")
        
        else:
            logger.error(f"Unsupported output type: {type(model_output)}")
            raise InvalidInputError(
                "Unsupported model output type",
                details={"type": str(type(model_output))}
            )
        
        # Tensor → NumPy
        if isinstance(logits, torch.Tensor):
            logits = logits.detach().cpu().numpy()
        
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
        은닉 상태 추출
        
        방법 1: model_output에 포함된 경우
        방법 2: hook으로 캡처한 경우
        
        Args:
            model_output: 모델 출력
            layer_indices: 추출할 레이어 인덱스 (None이면 전체)
            
        Returns:
            hidden_states: List of (seq_len, hidden_dim) arrays
        """
        torch = self.torch
        hidden_states = None
        
        # Dict에서 추출
        if isinstance(model_output, dict) and "hidden_states" in model_output:
            hidden_states = model_output["hidden_states"]
            logger.debug("Extracted hidden states from dict")
        
        # Tuple에서 추출 (일반적으로 두 번째)
        elif isinstance(model_output, tuple) and len(model_output) > 1:
            if isinstance(model_output[1], (list, tuple)):
                hidden_states = model_output[1]
                logger.debug("Extracted hidden states from tuple")
        
        # Hook 캡처에서 가져오기
        elif "hidden_states" in self._captured_states:
            hidden_states = self._captured_states["hidden_states"]
            logger.debug("Using hook-captured hidden states")
        
        if hidden_states is None:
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
        
        # Tensor → NumPy
        result = []
        for idx, h in enumerate(hidden_states):
            if isinstance(h, torch.Tensor):
                h = h.detach().cpu().numpy()
            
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
    
    def register_hooks(self, layer_names: Optional[List[str]] = None):
        """
        모델에 forward hook 등록하여 중간 출력 캡처
        
        Args:
            layer_names: 캡처할 레이어 이름 (None이면 주요 레이어)
            
        Example:
            adapter.register_hooks(["transformer.h.0", "transformer.h.11"])
            output = model(input)
            hidden = adapter.extract_hidden_states(output)
            adapter.clear_hooks()  # 메모리 해제
            
        Raises:
            ModelError: 모델이 제공되지 않음
        """
        import torch.nn as nn
        
        if self.model is None:
            logger.error("Cannot register hooks: model not provided")
            raise ModelError(
                "Model not provided in __init__",
                details={"solution": "Pass model to PyTorchNativeAdapter(model=...)"}
            )
        
        self._captured_states["hidden_states"] = []
        
        def hook_fn(module, input, output):
            self._captured_states["hidden_states"].append(output)
        
        # 모든 레이어 또는 지정 레이어
        if layer_names is None:
            # 주요 레이어만 (Linear, TransformerEncoderLayer)
            count = 0
            for name, module in self.model.named_modules():
                if isinstance(module, (nn.Linear, nn.TransformerEncoderLayer)):
                    handle = module.register_forward_hook(hook_fn)
                    self._hooks.append(handle)
                    count += 1
            
            logger.info(f"Registered hooks on {count} layers (auto-detected)")
        else:
            # 지정된 레이어
            modules_dict = dict(self.model.named_modules())
            for name in layer_names:
                if name not in modules_dict:
                    logger.warning(f"Layer not found: {name}")
                    continue
                
                module = modules_dict[name]
                handle = module.register_forward_hook(hook_fn)
                self._hooks.append(handle)
            
            logger.info(
                f"Registered hooks on {len(self._hooks)} specified layers",
                extra={"layer_names": layer_names}
            )
    
    def clear_hooks(self):
        """
        등록된 hook 제거 및 캡처 데이터 삭제
        
        메모리 누수 방지를 위해 사용 후 반드시 호출
        """
        for handle in self._hooks:
            handle.remove()
        
        num_hooks = len(self._hooks)
        self._hooks.clear()
        self._captured_states.clear()
        
        logger.info(f"Cleared {num_hooks} hooks and captured states")
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        모델 정보 반환
        
        Returns:
            {
                "framework": "pytorch_native",
                "model_class": "...",
                "num_parameters": ...,
                "device": "..."
            }
        """
        import torch
        
        info = super().get_model_info()
        
        if self.model is not None:
            # 파라미터 수 계산
            num_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(
                p.numel() for p in self.model.parameters() if p.requires_grad
            )
            
            # 디바이스 확인
            try:
                device = str(next(self.model.parameters()).device)
            except StopIteration:
                device = "unknown"
            
            info.update({
                "model_class": self.model.__class__.__name__,
                "num_parameters": num_params,
                "trainable_parameters": trainable_params,
                "device": device,
            })
            
            logger.debug(f"Model info: {num_params:,} parameters on {device}")
        
        return info
    
    def __del__(self):
        """소멸자: hook 자동 정리"""
        if hasattr(self, '_hooks') and self._hooks:
            self.clear_hooks()
            logger.debug("Auto-cleared hooks in destructor")
    
    def __repr__(self) -> str:
        model_name = self.model.__class__.__name__ if self.model else "None"
        return f"PyTorchNativeAdapter(model={model_name}, framework={self.framework})"
