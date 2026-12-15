"""
PyTorch 네이티브 구현용 Adapter

HuggingFace가 아닌 순수 PyTorch 모델 지원
(DeepMind, OpenAI 등의 독자 구현)
"""
from typing import Any, Optional, List, Dict
import numpy as np

from models.adapters.base_model_adapter import BaseModelAdapter, ModelFramework
from models.logits_observer import LogitsDistributionObserver


class PyTorchNativeAdapter(BaseModelAdapter):
    """
    순수 PyTorch nn.Module 출력 처리.
    
    가정:
    - model.forward()가 dict 반환
    - {"logits": ..., "hidden_states": [...], ...}
    
    또는:
    - 직접 hook으로 중간 출력 캡처
    """
    
    def __init__(self, model=None):
        super().__init__(framework=ModelFramework.PYTORCH_NATIVE)
        self.model = model
        self.observer = LogitsDistributionObserver()
        self._hooks = []
        self._captured_states = {}
    
    def extract_logits(self, model_output: Any) -> np.ndarray:
        """
        PyTorch 출력에서 로짓 추출.
        
        지원 형식:
        1. Dict: {"logits": tensor, ...}
        2. Tuple: (logits, hidden_states, ...)
        3. Tensor: 직접 로짓
        """
        import torch
        
        # Dict 형식
        if isinstance(model_output, dict):
            if "logits" in model_output:
                logits = model_output["logits"]
            else:
                raise ValueError("Dict must contain 'logits' key")
        
        # Tuple 형식 (첫 번째가 로짓)
        elif isinstance(model_output, tuple):
            logits = model_output[0]
        
        # Tensor 직접
        elif isinstance(model_output, torch.Tensor):
            logits = model_output
        
        else:
            raise ValueError(f"Unsupported output type: {type(model_output)}")
        
        # Tensor → NumPy
        if isinstance(logits, torch.Tensor):
            logits = logits.detach().cpu().numpy()
        
        # 차원 처리: (batch, seq_len, vocab) → 마지막 토큰
        if logits.ndim == 3:
            logits = logits[0, -1, :]  # [batch=0, 마지막 토큰, :]
        elif logits.ndim == 2:
            logits = logits[-1, :]
        
        return logits
    
    def extract_hidden_states(
        self,
        model_output: Any,
        layer_indices: List[int] = None
    ) -> Optional[List[np.ndarray]]:
        """
        은닉 상태 추출.
        
        방법 1: model_output에 포함된 경우
        방법 2: hook으로 캡처한 경우
        """
        import torch
        
        hidden_states = None
        
        # Dict에서 추출
        if isinstance(model_output, dict) and "hidden_states" in model_output:
            hidden_states = model_output["hidden_states"]
        
        # Tuple에서 추출 (일반적으로 두 번째)
        elif isinstance(model_output, tuple) and len(model_output) > 1:
            if isinstance(model_output[1], (list, tuple)):
                hidden_states = model_output[1]
        
        # Hook 캡처에서 가져오기
        elif "hidden_states" in self._captured_states:
            hidden_states = self._captured_states["hidden_states"]
        
        if hidden_states is None:
            return None
        
        # 레이어 필터링
        if layer_indices is not None:
            hidden_states = [hidden_states[i] for i in layer_indices]
        
        # Tensor → NumPy
        result = []
        for h in hidden_states:
            if isinstance(h, torch.Tensor):
                h = h.detach().cpu().numpy()
            # (batch, seq_len, hidden_dim) → (seq_len, hidden_dim)
            if h.ndim == 3:
                h = h[0]
            result.append(h)
        
        return result
    
    def extract_state(self, model_output: Any) -> np.ndarray:
        """
        측정 기반 상태 벡터.
        
        Returns:
            [entropy, max_prob] (2D)
        """
        logits = self.extract_logits(model_output)
        measurements = self.observer.observe_distribution(logits)
        
        return np.array([
            measurements["entropy"],
            measurements["max_probability"]
        ])
    
    def register_hooks(self, layer_names: List[str] = None):
        """
        모델에 forward hook을 등록하여 중간 출력 캡처.
        
        Args:
            layer_names: 캡처할 레이어 이름 (None이면 전부)
        
        Example:
            adapter.register_hooks(["transformer.h.0", "transformer.h.11"])
            output = model(input)
            hidden = adapter.extract_hidden_states(output)
        """
        import torch.nn as nn
        
        if self.model is None:
            raise ValueError("Model not provided")
        
        self._captured_states["hidden_states"] = []
        
        def hook_fn(module, input, output):
            self._captured_states["hidden_states"].append(output)
        
        # 모든 레이어 또는 지정 레이어
        if layer_names is None:
            # 모든 Linear/Transformer 레이어
            for name, module in self.model.named_modules():
                if isinstance(module, (nn.Linear, nn.TransformerEncoderLayer)):
                    handle = module.register_forward_hook(hook_fn)
                    self._hooks.append(handle)
        else:
            for name in layer_names:
                module = dict(self.model.named_modules())[name]
                handle = module.register_forward_hook(hook_fn)
                self._hooks.append(handle)
    
    def clear_hooks(self):
        """등록된 hook 제거"""
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
        self._captured_states.clear()
    
    def get_model_info(self) -> Dict[str, Any]:
        """모델 정보"""
        import torch
        
        info = super().get_model_info()
        
        if self.model is not None:
            # 파라미터 수 계산
            num_params = sum(p.numel() for p in self.model.parameters())
            
            info.update({
                "model_class": self.model.__class__.__name__,
                "num_parameters": num_params,
                "device": str(next(self.model.parameters()).device),
            })
        
        return info
