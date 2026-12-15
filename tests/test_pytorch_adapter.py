"""
Tests for PyTorch Native Adapter
"""

import pytest
import numpy as np

# Optional dependency: skip tests if PyTorch not installed
torch = pytest.importorskip("torch")
nn = pytest.importorskip("torch.nn")

from models.adapters.pytorch_adapter import PyTorchNativeAdapter
from core.exceptions import InvalidInputError, ModelError


class SimpleTransformer(nn.Module):
    """테스트용 간단한 Transformer 모델"""
    
    def __init__(self, vocab_size=100, hidden_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.transformer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            batch_first=True
        )
        self.output = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, x):
        embedded = self.embedding(x)
        transformed = self.transformer(embedded)
        logits = self.output(transformed)
        return logits


@pytest.fixture
def simple_model():
    """간단한 테스트 모델"""
    return SimpleTransformer()


@pytest.fixture
def mock_logits_3d():
    """3D 로짓 텐서 (batch, seq_len, vocab)"""
    return torch.randn(1, 5, 100)


@pytest.fixture
def mock_logits_2d():
    """2D 로짓 텐서 (seq_len, vocab)"""
    return torch.randn(5, 100)


@pytest.fixture
def mock_logits_1d():
    """1D 로짓 텐서 (vocab)"""
    return torch.randn(100)


class TestPyTorchNativeAdapter:
    """PyTorch Native Adapter 테스트"""
    
    def test_initialization(self):
        """어댑터 초기화"""
        adapter = PyTorchNativeAdapter()
        assert adapter.framework.name == "PYTORCH_NATIVE"
        assert adapter.model is None
    
    def test_initialization_with_model(self, simple_model):
        """모델과 함께 초기화"""
        adapter = PyTorchNativeAdapter(model=simple_model)
        assert adapter.model is simple_model
        assert adapter.framework.name == "PYTORCH_NATIVE"
    
    def test_extract_logits_from_dict(self, mock_logits_3d):
        """Dict 형식에서 로짓 추출"""
        adapter = PyTorchNativeAdapter()
        output = {"logits": mock_logits_3d}
        
        logits = adapter.extract_logits(output)
        
        assert isinstance(logits, np.ndarray)
        assert logits.shape == (100,)  # 마지막 토큰만
    
    def test_extract_logits_from_tuple(self, mock_logits_3d):
        """Tuple 형식에서 로짓 추출"""
        adapter = PyTorchNativeAdapter()
        output = (mock_logits_3d, None)
        
        logits = adapter.extract_logits(output)
        
        assert isinstance(logits, np.ndarray)
        assert logits.shape == (100,)
    
    def test_extract_logits_from_tensor_3d(self, mock_logits_3d):
        """3D 텐서 직접 처리"""
        adapter = PyTorchNativeAdapter()
        
        logits = adapter.extract_logits(mock_logits_3d)
        
        assert isinstance(logits, np.ndarray)
        assert logits.shape == (100,)  # (1, 5, 100) → (100,)
    
    def test_extract_logits_from_tensor_2d(self, mock_logits_2d):
        """2D 텐서 직접 처리"""
        adapter = PyTorchNativeAdapter()
        
        logits = adapter.extract_logits(mock_logits_2d)
        
        assert isinstance(logits, np.ndarray)
        assert logits.shape == (100,)  # (5, 100) → (100,)
    
    def test_extract_logits_from_tensor_1d(self, mock_logits_1d):
        """1D 텐서 직접 처리"""
        adapter = PyTorchNativeAdapter()
        
        logits = adapter.extract_logits(mock_logits_1d)
        
        assert isinstance(logits, np.ndarray)
        assert logits.shape == (100,)  # 그대로 유지
    
    def test_extract_logits_dict_missing_key(self):
        """Dict에 'logits' 키 없음"""
        adapter = PyTorchNativeAdapter()
        output = {"hidden_states": []}
        
        with pytest.raises(InvalidInputError, match="must contain 'logits'"):
            adapter.extract_logits(output)
    
    def test_extract_logits_unsupported_type(self):
        """지원하지 않는 타입"""
        adapter = PyTorchNativeAdapter()
        
        with pytest.raises(InvalidInputError, match="Unsupported model output"):
            adapter.extract_logits("not a valid output")
    
    def test_extract_state(self, mock_logits_3d):
        """상태 벡터 추출"""
        adapter = PyTorchNativeAdapter()
        
        state = adapter.extract_state(mock_logits_3d)
        
        assert isinstance(state, np.ndarray)
        assert state.shape == (2,)
        assert state[0] >= 0  # entropy
        assert 0 <= state[1] <= 1  # max_prob
    
    def test_extract_hidden_states_from_dict(self):
        """Dict에서 hidden states 추출"""
        adapter = PyTorchNativeAdapter()
        
        hidden = [torch.randn(1, 5, 64) for _ in range(3)]  # 3 layers
        output = {"logits": torch.randn(1, 5, 100), "hidden_states": hidden}
        
        result = adapter.extract_hidden_states(output)
        
        assert result is not None
        assert len(result) == 3
        assert all(isinstance(h, np.ndarray) for h in result)
        assert all(h.shape == (5, 64) for h in result)  # (batch, seq, hidden) → (seq, hidden)
    
    def test_extract_hidden_states_with_layer_indices(self):
        """특정 레이어만 추출"""
        adapter = PyTorchNativeAdapter()
        
        hidden = [torch.randn(1, 5, 64) for _ in range(5)]
        output = {"hidden_states": hidden}
        
        result = adapter.extract_hidden_states(output, layer_indices=[0, 2, 4])
        
        assert len(result) == 3
    
    def test_extract_hidden_states_invalid_indices(self):
        """잘못된 레이어 인덱스"""
        adapter = PyTorchNativeAdapter()
        
        hidden = [torch.randn(1, 5, 64) for _ in range(3)]
        output = {"hidden_states": hidden}
        
        with pytest.raises(InvalidInputError, match="Invalid layer indices"):
            adapter.extract_hidden_states(output, layer_indices=[0, 10])
    
    def test_extract_hidden_states_none(self):
        """Hidden states 없음"""
        adapter = PyTorchNativeAdapter()
        output = {"logits": torch.randn(1, 5, 100)}
        
        result = adapter.extract_hidden_states(output)
        
        assert result is None
    
    def test_register_hooks(self, simple_model):
        """Hook 등록"""
        adapter = PyTorchNativeAdapter(model=simple_model)
        
        adapter.register_hooks()
        
        assert len(adapter._hooks) > 0
        
        # 정리
        adapter.clear_hooks()
    
    def test_register_hooks_no_model(self):
        """모델 없이 hook 등록 시도"""
        adapter = PyTorchNativeAdapter()
        
        with pytest.raises(ModelError, match="Model not provided"):
            adapter.register_hooks()
    
    def test_clear_hooks(self, simple_model):
        """Hook 정리"""
        adapter = PyTorchNativeAdapter(model=simple_model)
        adapter.register_hooks()
        
        num_hooks = len(adapter._hooks)
        assert num_hooks > 0
        
        adapter.clear_hooks()
        
        assert len(adapter._hooks) == 0
        assert len(adapter._captured_states) == 0
    
    def test_hook_capture_integration(self, simple_model):
        """Hook으로 hidden states 캡처 통합 테스트"""
        adapter = PyTorchNativeAdapter(model=simple_model)
        adapter.register_hooks()
        
        # 모델 실행
        input_ids = torch.randint(0, 100, (1, 5))
        output = simple_model(input_ids)
        
        # Hook으로 캡처된 hidden states 추출
        hidden = adapter.extract_hidden_states(output)
        
        assert hidden is not None
        assert len(hidden) > 0
        
        adapter.clear_hooks()
    
    def test_get_model_info_no_model(self):
        """모델 없을 때 정보"""
        adapter = PyTorchNativeAdapter()
        info = adapter.get_model_info()
        
        assert "framework" in info
        assert info["framework"] == "pytorch_native"
    
    def test_get_model_info_with_model(self, simple_model):
        """모델 있을 때 정보"""
        adapter = PyTorchNativeAdapter(model=simple_model)
        info = adapter.get_model_info()
        
        assert "model_class" in info
        assert info["model_class"] == "SimpleTransformer"
        assert "num_parameters" in info
        assert info["num_parameters"] > 0
        assert "device" in info
    
    def test_repr(self, simple_model):
        """문자열 표현"""
        adapter = PyTorchNativeAdapter(model=simple_model)
        repr_str = repr(adapter)
        
        assert "PyTorchNativeAdapter" in repr_str
        assert "SimpleTransformer" in repr_str


class TestPyTorchAdapterIntegration:
    """통합 테스트"""
    
    def test_full_workflow(self, simple_model):
        """전체 워크플로우"""
        adapter = PyTorchNativeAdapter(model=simple_model)
        
        # 1. 모델 실행
        input_ids = torch.randint(0, 100, (1, 5))
        output = simple_model(input_ids)
        
        # 2. 로짓 추출
        logits = adapter.extract_logits(output)
        assert logits.shape == (100,)
        
        # 3. 상태 추출
        state = adapter.extract_state(output)
        assert state.shape == (2,)
        
        # 4. 모델 정보
        info = adapter.get_model_info()
        assert info["num_parameters"] > 0
    
    def test_hook_workflow(self, simple_model):
        """Hook 기반 워크플로우"""
        adapter = PyTorchNativeAdapter(model=simple_model)
        
        # 1. Hook 등록
        adapter.register_hooks()
        
        # 2. 모델 실행
        input_ids = torch.randint(0, 100, (1, 5))
        output = simple_model(input_ids)
        
        # 3. Hidden states 추출
        hidden = adapter.extract_hidden_states(output)
        assert hidden is not None
        assert len(hidden) > 0
        
        # 4. Hook 정리
        adapter.clear_hooks()
        assert len(adapter._hooks) == 0
    
    def test_multiple_format_support(self):
        """다양한 출력 형식 지원"""
        adapter = PyTorchNativeAdapter()
        
        # Dict 형식
        dict_output = {"logits": torch.randn(1, 5, 100)}
        logits1 = adapter.extract_logits(dict_output)
        
        # Tuple 형식
        tuple_output = (torch.randn(1, 5, 100), [])
        logits2 = adapter.extract_logits(tuple_output)
        
        # Tensor 직접
        tensor_output = torch.randn(1, 5, 100)
        logits3 = adapter.extract_logits(tensor_output)
        
        # 모두 같은 형태
        assert logits1.shape == logits2.shape == logits3.shape == (100,)
