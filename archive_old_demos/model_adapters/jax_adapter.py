"""
JAX/Flax Adapter

DeepMind 스타일 구현 지원
"""
from typing import Any, Optional, List, Dict
import numpy as np

from models.adapters.base_model_adapter import BaseModelAdapter, ModelFramework
from models.logits_observer import LogitsDistributionObserver


class JAXFlaxAdapter(BaseModelAdapter):
    """
    JAX/Flax 모델 출력 처리.
    
    JAX는 immutable이므로 출력이 명시적으로 반환됨.
    
    가정:
    - apply() 함수가 dict 반환
    - {"logits": ..., "intermediates": {...}}
    """
    
    def __init__(self, params=None, apply_fn=None):
        super().__init__(framework=ModelFramework.JAX_FLAX)
        self.params = params
        self.apply_fn = apply_fn
        self.observer = LogitsDistributionObserver()
    
    def extract_logits(self, model_output: Any) -> np.ndarray:
        """
        JAX 출력에서 로짓 추출.
        
        JAX 배열은 이미 NumPy 호환.
        """
        import jax.numpy as jnp
        
        # Dict 형식
        if isinstance(model_output, dict):
            if "logits" in model_output:
                logits = model_output["logits"]
            else:
                raise ValueError("Dict must contain 'logits' key")
        
        # 직접 배열
        elif isinstance(model_output, (jnp.ndarray, np.ndarray)):
            logits = model_output
        
        else:
            raise ValueError(f"Unsupported output type: {type(model_output)}")
        
        # JAX → NumPy
        if hasattr(logits, "device"):  # JAX array
            logits = np.array(logits)
        
        # 차원 처리
        if logits.ndim == 3:
            logits = logits[0, -1, :]
        elif logits.ndim == 2:
            logits = logits[-1, :]
        
        return logits
    
    def extract_hidden_states(
        self,
        model_output: Any,
        layer_indices: List[int] = None
    ) -> Optional[List[np.ndarray]]:
        """
        Flax intermediates에서 은닉 상태 추출.
        
        Flax는 mutable=["intermediates"]로 중간 출력 반환.
        """
        import jax.numpy as jnp
        
        hidden_states = None
        
        # Flax 형식: (output, {"intermediates": {...}})
        if isinstance(model_output, tuple) and len(model_output) == 2:
            _, variables = model_output
            if "intermediates" in variables:
                intermediates = variables["intermediates"]
                # 레이어별 출력 찾기
                hidden_states = []
                for key in sorted(intermediates.keys()):
                    if "hidden" in key or "layer" in key:
                        hidden_states.append(intermediates[key])
        
        # Dict 직접
        elif isinstance(model_output, dict):
            if "hidden_states" in model_output:
                hidden_states = model_output["hidden_states"]
            elif "intermediates" in model_output:
                hidden_states = list(model_output["intermediates"].values())
        
        if not hidden_states:
            return None
        
        # 레이어 필터링
        if layer_indices is not None:
            hidden_states = [hidden_states[i] for i in layer_indices]
        
        # JAX → NumPy
        result = []
        for h in hidden_states:
            if hasattr(h, "device"):  # JAX array
                h = np.array(h)
            if h.ndim == 3:
                h = h[0]
            result.append(h)
        
        return result
    
    def extract_state(self, model_output: Any) -> np.ndarray:
        """측정 기반 상태"""
        logits = self.extract_logits(model_output)
        measurements = self.observer.observe_distribution(logits)
        
        return np.array([
            measurements["entropy"],
            measurements["max_probability"]
        ])
    
    def apply_with_intermediates(self, inputs, capture_intermediates=True):
        """
        Flax 모델을 intermediates 캡처 모드로 실행.
        
        Args:
            inputs: 입력
            capture_intermediates: 중간 출력 캡처 여부
        
        Returns:
            (output, intermediates)
        """
        if self.apply_fn is None or self.params is None:
            raise ValueError("apply_fn and params required")
        
        if capture_intermediates:
            # Flax mutable 모드
            output, variables = self.apply_fn(
                self.params,
                inputs,
                mutable=["intermediates"]
            )
            return output, variables
        else:
            output = self.apply_fn(self.params, inputs)
            return output, {}
    
    def get_model_info(self) -> Dict[str, Any]:
        """모델 정보"""
        import jax
        
        info = super().get_model_info()
        
        if self.params is not None:
            # 파라미터 수 계산
            num_params = sum(
                x.size for x in jax.tree_util.tree_leaves(self.params)
            )
            
            info.update({
                "num_parameters": num_params,
                "jax_version": jax.__version__,
            })
        
        return info
