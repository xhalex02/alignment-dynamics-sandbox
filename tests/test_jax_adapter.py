"""
Tests for JAX/Flax Adapter
"""

import pytest
import numpy as np

# Optional dependency: skip tests if JAX not installed
jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from models.adapters.jax_adapter import JAXFlaxAdapter
from core.exceptions import InvalidInputError, ModelError, InferenceError


@pytest.fixture
def mock_logits_3d():
    """3D JAX 로짓 배열 (batch, seq_len, vocab)"""
    return jnp.array(np.random.randn(1, 5, 100))


@pytest.fixture
def mock_logits_2d():
    """2D JAX 로짓 배열 (seq_len, vocab)"""
    return jnp.array(np.random.randn(5, 100))


@pytest.fixture
def mock_logits_1d():
    """1D JAX 로짓 배열 (vocab)"""
    return jnp.array(np.random.randn(100))


@pytest.fixture
def mock_dict_output(mock_logits_3d):
    """Dict 형식 출력"""
    return {
        "logits": mock_logits_3d,
        "hidden_states": [
            jnp.array(np.random.randn(1, 5, 64)),
            jnp.array(np.random.randn(1, 5, 64)),
        ]
    }


@pytest.fixture
def mock_flax_output(mock_logits_3d):
    """Flax 형식 출력 (output, variables)"""
    output = mock_logits_3d
    variables = {
        "intermediates": {
            "layer_0_hidden": jnp.array(np.random.randn(1, 5, 64)),
            "layer_1_hidden": jnp.array(np.random.randn(1, 5, 64)),
        }
    }
    return (output, variables)


@pytest.fixture
def simple_params():
    """간단한 JAX 파라미터 pytree"""
    return {
        "dense": {
            "kernel": jnp.ones((64, 100)),
            "bias": jnp.zeros((100,))
        }
    }


@pytest.fixture
def simple_apply_fn():
    """간단한 Flax apply 함수"""
    def apply_fn(params, inputs, mutable=None):
        # 단순 선형 변환
        output = jnp.dot(inputs, params["dense"]["kernel"]) + params["dense"]["bias"]
        
        if mutable and "intermediates" in mutable:
            # Intermediates 반환
            variables = {
                "intermediates": {
                    "hidden_0": inputs,
                    "hidden_1": output
                }
            }
            return output, variables
        else:
            return output
    
    return apply_fn


class TestJAXFlaxAdapter:
    """JAX/Flax Adapter 테스트"""
    
    def test_initialization(self):
        """어댑터 초기화"""
        adapter = JAXFlaxAdapter()
        assert adapter.framework.value == "jax_flax"
        assert adapter.jax is not None
        assert adapter.jnp is not None
    
    def test_initialization_with_params(self, simple_params, simple_apply_fn):
        """파라미터와 apply_fn으로 초기화"""
        adapter = JAXFlaxAdapter(params=simple_params, apply_fn=simple_apply_fn)
        assert adapter.params is not None
        assert adapter.apply_fn is not None
    
    def test_extract_logits_from_3d_array(self, mock_logits_3d):
        """3D 배열에서 로짓 추출"""
        adapter = JAXFlaxAdapter()
        logits = adapter.extract_logits(mock_logits_3d)
        
        assert isinstance(logits, np.ndarray)
        assert logits.ndim == 1
        assert logits.shape[0] == 100  # vocab_size
    
    def test_extract_logits_from_2d_array(self, mock_logits_2d):
        """2D 배열에서 로짓 추출"""
        adapter = JAXFlaxAdapter()
        logits = adapter.extract_logits(mock_logits_2d)
        
        assert isinstance(logits, np.ndarray)
        assert logits.ndim == 1
        assert logits.shape[0] == 100
    
    def test_extract_logits_from_1d_array(self, mock_logits_1d):
        """1D 배열에서 로짓 추출 (이미 마지막 토큰)"""
        adapter = JAXFlaxAdapter()
        logits = adapter.extract_logits(mock_logits_1d)
        
        assert isinstance(logits, np.ndarray)
        assert logits.ndim == 1
        assert logits.shape[0] == 100
    
    def test_extract_logits_from_dict(self, mock_dict_output):
        """Dict 출력에서 로짓 추출"""
        adapter = JAXFlaxAdapter()
        logits = adapter.extract_logits(mock_dict_output)
        
        assert isinstance(logits, np.ndarray)
        assert logits.ndim == 1
        assert logits.shape[0] == 100
    
    def test_extract_logits_from_tuple(self, mock_flax_output):
        """Tuple (Flax) 출력에서 로짓 추출"""
        adapter = JAXFlaxAdapter()
        logits = adapter.extract_logits(mock_flax_output)
        
        assert isinstance(logits, np.ndarray)
        assert logits.ndim == 1
        assert logits.shape[0] == 100
    
    def test_extract_logits_missing_key(self):
        """Dict에 'logits' 키 없을 때 에러"""
        adapter = JAXFlaxAdapter()
        invalid_dict = {"output": jnp.array([1, 2, 3])}
        
        with pytest.raises(InvalidInputError) as exc_info:
            adapter.extract_logits(invalid_dict)
        
        assert "logits" in str(exc_info.value)
        assert "available_keys" in exc_info.value.details
    
    def test_extract_logits_invalid_type(self):
        """지원하지 않는 타입"""
        adapter = JAXFlaxAdapter()
        
        with pytest.raises(InvalidInputError) as exc_info:
            adapter.extract_logits("invalid")
        
        assert "Unsupported" in str(exc_info.value)
    
    def test_extract_hidden_states_from_dict(self, mock_dict_output):
        """Dict에서 은닉 상태 추출"""
        adapter = JAXFlaxAdapter()
        hidden = adapter.extract_hidden_states(mock_dict_output)
        
        assert hidden is not None
        assert len(hidden) == 2
        assert all(isinstance(h, np.ndarray) for h in hidden)
        assert all(h.ndim == 2 for h in hidden)  # (seq_len, hidden_dim)
    
    def test_extract_hidden_states_from_flax(self, mock_flax_output):
        """Flax intermediates에서 은닉 상태 추출"""
        adapter = JAXFlaxAdapter()
        hidden = adapter.extract_hidden_states(mock_flax_output)
        
        assert hidden is not None
        assert len(hidden) == 2
        assert all(isinstance(h, np.ndarray) for h in hidden)
    
    def test_extract_hidden_states_with_layer_indices(self, mock_dict_output):
        """특정 레이어만 추출"""
        adapter = JAXFlaxAdapter()
        hidden = adapter.extract_hidden_states(mock_dict_output, layer_indices=[0])
        
        assert hidden is not None
        assert len(hidden) == 1
    
    def test_extract_hidden_states_invalid_indices(self, mock_dict_output):
        """잘못된 레이어 인덱스"""
        adapter = JAXFlaxAdapter()
        
        with pytest.raises(InvalidInputError) as exc_info:
            adapter.extract_hidden_states(mock_dict_output, layer_indices=[10])
        
        assert "Invalid layer indices" in str(exc_info.value)
    
    def test_extract_hidden_states_none(self, mock_logits_3d):
        """은닉 상태 없을 때 None 반환"""
        adapter = JAXFlaxAdapter()
        hidden = adapter.extract_hidden_states(mock_logits_3d)
        
        assert hidden is None
    
    def test_extract_state(self, mock_logits_3d):
        """측정 기반 상태 벡터 추출"""
        adapter = JAXFlaxAdapter()
        state = adapter.extract_state(mock_logits_3d)
        
        assert isinstance(state, np.ndarray)
        assert state.shape == (2,)
        
        entropy, max_prob = state
        assert 0 <= entropy  # 엔트로피는 비음수
        assert 0 <= max_prob <= 1  # 확률
    
    def test_apply_with_intermediates_capture(self, simple_params, simple_apply_fn):
        """Intermediates 캡처 모드로 실행"""
        adapter = JAXFlaxAdapter(params=simple_params, apply_fn=simple_apply_fn)
        inputs = jnp.ones((1, 5, 64))
        
        output, variables = adapter.apply_with_intermediates(inputs, capture_intermediates=True)
        
        assert output is not None
        assert "intermediates" in variables
        assert len(variables["intermediates"]) == 2
    
    def test_apply_with_intermediates_no_capture(self, simple_params, simple_apply_fn):
        """일반 모드로 실행"""
        adapter = JAXFlaxAdapter(params=simple_params, apply_fn=simple_apply_fn)
        inputs = jnp.ones((1, 5, 64))
        
        output, variables = adapter.apply_with_intermediates(inputs, capture_intermediates=False)
        
        assert output is not None
        assert variables == {}
    
    def test_apply_with_intermediates_no_model(self):
        """모델 없이 실행하면 에러"""
        adapter = JAXFlaxAdapter()
        inputs = jnp.ones((1, 5, 64))
        
        with pytest.raises(ModelError) as exc_info:
            adapter.apply_with_intermediates(inputs)
        
        assert "apply_fn" in str(exc_info.value)
        assert "params" in str(exc_info.value)
    
    def test_get_model_info_no_params(self):
        """파라미터 없을 때 모델 정보"""
        adapter = JAXFlaxAdapter()
        info = adapter.get_model_info()
        
        assert "framework" in info
        assert info["framework"] == "jax_flax"
        assert "jax_version" in info
    
    def test_get_model_info_with_params(self, simple_params, simple_apply_fn):
        """파라미터 있을 때 모델 정보"""
        adapter = JAXFlaxAdapter(params=simple_params, apply_fn=simple_apply_fn)
        info = adapter.get_model_info()
        
        assert "framework" in info
        assert "jax_version" in info
        assert "num_parameters" in info
        assert info["num_parameters"] > 0
    
    def test_repr(self):
        """문자열 표현"""
        adapter = JAXFlaxAdapter()
        repr_str = repr(adapter)
        
        assert "JAXFlaxAdapter" in repr_str
        assert "jax_flax" in repr_str
    
    def test_jax_to_numpy_conversion(self, mock_logits_3d):
        """JAX 배열이 NumPy로 변환됨"""
        adapter = JAXFlaxAdapter()
        logits = adapter.extract_logits(mock_logits_3d)
        
        # NumPy 배열이어야 함 (JAX 배열 아님)
        assert isinstance(logits, np.ndarray)
        assert not hasattr(logits, "device")  # JAX 배열은 device 속성이 있음
    
    def test_integration_full_pipeline(self, simple_params, simple_apply_fn):
        """전체 파이프라인 통합 테스트"""
        adapter = JAXFlaxAdapter(params=simple_params, apply_fn=simple_apply_fn)
        inputs = jnp.ones((1, 5, 64))
        
        # 1. 모델 실행
        output, variables = adapter.apply_with_intermediates(inputs)
        
        # 2. 로짓 추출
        logits = adapter.extract_logits(output)
        assert logits.shape == (100,)
        
        # 3. 은닉 상태 추출
        hidden = adapter.extract_hidden_states((output, variables))
        assert hidden is not None
        assert len(hidden) == 2
        
        # 4. 상태 벡터 추출
        state = adapter.extract_state(output)
        assert state.shape == (2,)
        
        # 5. 모델 정보
        info = adapter.get_model_info()
        assert info["num_parameters"] > 0
