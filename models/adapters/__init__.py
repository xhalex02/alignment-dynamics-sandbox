from .base_model_adapter import BaseModelAdapter
from .synthetic_adapter import SyntheticDataAdapter

# 옵션: OpenAI API 연동 (연구팀용)
# pip install openai>=1.0.0 필요
try:
    from .openai_adapter import OpenAIAdapter
    _has_openai = True
except ImportError:
    _has_openai = False

# 옵션: PyTorch 네이티브 모델 연동
try:
    from .pytorch_adapter import PyTorchNativeAdapter
    _has_pytorch = True
except ImportError:
    _has_pytorch = False

# 옵션: JAX/Flax 모델 연동
# pip install jax jaxlib flax 필요
try:
    from .jax_adapter import JAXFlaxAdapter
    _has_jax = True
except ImportError:
    _has_jax = False

# __all__ 동적 구성
__all__ = ["BaseModelAdapter", "SyntheticDataAdapter"]
if _has_openai:
    __all__.append("OpenAIAdapter")
if _has_pytorch:
    __all__.append("PyTorchNativeAdapter")
if _has_jax:
    __all__.append("JAXFlaxAdapter")

