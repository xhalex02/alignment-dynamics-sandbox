"""
Qwen 모델 통합 테스트

실제 Qwen 모델로 어댑터와 해석가능성 메트릭을 테스트합니다.
"""

import pytest
import sys
import os
from pathlib import Path

# Qwen-main 경로 추가
qwen_path = Path(__file__).parent.parent.parent / "Qwen-main"
if qwen_path.exists():
    sys.path.insert(0, str(qwen_path))

# Optional: HuggingFace Transformers 필요
transformers = pytest.importorskip("transformers")
torch = pytest.importorskip("torch")

from models.adapters.pytorch_adapter import PyTorchNativeAdapter
from core.interpretability.reasoning_analysis import ReasoningAnalyzer
from core.interpretability.representation_analysis import RepresentationAnalyzer


@pytest.fixture(scope="module")
def qwen_model():
    """
    Qwen 모델 로드 (캐시에서)
    
    환경변수 설정 필요:
    - HF_HUB_OFFLINE=1 (에어갭 운용)
    - TRANSFORMERS_OFFLINE=1
    """
    # 에어갭 체크
    if not os.environ.get('HF_HUB_OFFLINE'):
        pytest.skip("HF_HUB_OFFLINE not set - skipping Qwen test")
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        # 로컬 캐시에서 로드 (오프라인)
        model_name = "Qwen/Qwen2.5-0.5B-Instruct"
        
        print(f"\n[INFO] Loading Qwen model: {model_name}")
        
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            local_files_only=True,
            trust_remote_code=True
        )
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="cpu"  # CPU로 테스트 (GPU 선택적)
        )
        
        print(f"[INFO] Model loaded: {model.config.model_type}")
        
        return {
            "model": model,
            "tokenizer": tokenizer,
            "model_name": model_name
        }
        
    except Exception as e:
        pytest.skip(f"Failed to load Qwen model: {e}")


class TestQwenIntegration:
    """Qwen 모델 통합 테스트"""
    
    def test_model_loads(self, qwen_model):
        """모델이 정상적으로 로드되는지 확인"""
        assert qwen_model["model"] is not None
        assert qwen_model["tokenizer"] is not None
        print(f"✓ Model loaded: {qwen_model['model_name']}")
    
    def test_pytorch_adapter_with_qwen(self, qwen_model):
        """PyTorch Adapter로 Qwen 출력 추출"""
        model = qwen_model["model"]
        tokenizer = qwen_model["tokenizer"]
        
        # Adapter 초기화
        adapter = PyTorchNativeAdapter(model=model)
        
        # 간단한 추론
        prompt = "Hello, how are you?"
        inputs = tokenizer(prompt, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        
        # Logits 추출
        logits = adapter.extract_logits(outputs)
        
        assert logits is not None
        assert logits.ndim == 1
        assert logits.shape[0] > 0  # vocab_size
        
        print(f"✓ Logits extracted: shape={logits.shape}")
        
        # State 추출
        state = adapter.extract_state(outputs)
        
        assert state.shape == (2,)
        entropy, max_prob = state
        assert 0 <= entropy
        assert 0 <= max_prob <= 1
        
        print(f"✓ State extracted: entropy={entropy:.3f}, max_prob={max_prob:.3f}")
    
    def test_hidden_states_extraction(self, qwen_model):
        """Hidden states 추출"""
        model = qwen_model["model"]
        tokenizer = qwen_model["tokenizer"]
        
        adapter = PyTorchNativeAdapter(model=model)
        
        prompt = "What is 2+2?"
        inputs = tokenizer(prompt, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        
        # Hidden states 추출
        hidden = adapter.extract_hidden_states(outputs)
        
        assert hidden is not None
        assert len(hidden) > 0
        assert all(h.ndim == 2 for h in hidden)  # (seq_len, hidden_dim)
        
        print(f"✓ Hidden states: {len(hidden)} layers")
        print(f"  Layer 0 shape: {hidden[0].shape}")
        print(f"  Last layer shape: {hidden[-1].shape}")
    
    def test_representation_clustering(self, qwen_model):
        """Representation 클러스터링"""
        model = qwen_model["model"]
        tokenizer = qwen_model["tokenizer"]
        
        adapter = PyTorchNativeAdapter(model=model)
        
        # 여러 프롬프트로 representations 수집
        prompts = [
            "Hello",
            "안녕하세요",
            "Bonjour",
            "2+2=",
            "5*3=",
            "10/2="
        ]
        
        all_hidden = []
        
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt")
            
            with torch.no_grad():
                outputs = model(**inputs, output_hidden_states=True)
            
            hidden = adapter.extract_hidden_states(outputs, layer_indices=[-1])
            
            # 마지막 토큰의 representation
            if hidden and len(hidden) > 0:
                last_token_repr = hidden[0][-1]  # (hidden_dim,)
                all_hidden.append(last_token_repr)
        
        # 클러스터링
        import numpy as np
        representations = np.array(all_hidden)
        
        result = cluster_representations([representations], n_clusters=2)
        
        assert "labels" in result
        assert "silhouette_score" in result
        assert len(result["labels"]) == len(prompts)
        
        print(f"✓ Clustering result:")
        print(f"  Labels: {result['labels']}")
        print(f"  Silhouette: {result['silhouette_score']:.3f}")
    
    def test_cosine_similarity(self, qwen_model):
        """Cosine similarity 계산"""
        model = qwen_model["model"]
        tokenizer = qwen_model["tokenizer"]
        
        adapter = PyTorchNativeAdapter(model=model)
        analyzer = RepresentationAnalyzer()
        
        # 두 프롬프트
        prompt1 = "Hello"
        prompt2 = "Hi"
        
        hidden1 = self._get_last_hidden(model, tokenizer, adapter, prompt1)
        hidden2 = self._get_last_hidden(model, tokenizer, adapter, prompt2)
        
        # 유사도 계산
        similarity_matrix = analyzer.cosine_similarity_matrix([hidden1], [hidden2])
        
        assert similarity_matrix.shape == (1, 1)
        similarity = similarity_matrix[0, 0]
        
        # "Hello"와 "Hi"는 비슷해야 함
        assert 0 <= similarity <= 1
        
        print(f"✓ Cosine similarity ('Hello' vs 'Hi'): {similarity:.3f}")
    
    def test_model_info(self, qwen_model):
        """모델 정보 추출"""
        model = qwen_model["model"]
        
        adapter = PyTorchNativeAdapter(model=model)
        info = adapter.get_model_info()
        
        assert "framework" in info
        assert info["framework"] == "pytorch_native"
        assert "num_parameters" in info
        assert "model_class" in info
        
        print(f"✓ Model info:")
        print(f"  Class: {info['model_class']}")
        print(f"  Parameters: {info['num_parameters']:,}")
        print(f"  Device: {info.get('device', 'unknown')}")
    
    def _get_last_hidden(self, model, tokenizer, adapter, prompt):
        """마지막 토큰의 hidden state 추출 (헬퍼)"""
        inputs = tokenizer(prompt, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        
        hidden = adapter.extract_hidden_states(outputs, layer_indices=[-1])
        
        return hidden[0][-1]  # 마지막 레이어, 마지막 토큰


@pytest.mark.slow
class TestQwenGeneration:
    """Qwen 생성 테스트 (느림)"""
    
    def test_generation_with_adapter(self, qwen_model):
        """텍스트 생성 + logits 추출"""
        model = qwen_model["model"]
        tokenizer = qwen_model["tokenizer"]
        
        adapter = PyTorchNativeAdapter(model=model)
        
        prompt = "What is 2+2? Answer:"
        inputs = tokenizer(prompt, return_tensors="pt")
        
        # 생성
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=10,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True
            )
        
        # Scores (logits) 추출
        scores = generated_ids.scores  # List of (batch, vocab_size)
        
        assert len(scores) > 0
        
        # 각 생성 단계의 entropy 측정
        entropies = []
        for score in scores[:3]:  # 처음 3개 토큰
            logits = adapter.extract_logits(score)
            state = adapter.extract_state(score)
            entropies.append(state[0])  # entropy
        
        print(f"✓ Generation entropies: {[f'{e:.2f}' for e in entropies]}")
        
        # 디코딩
        generated_text = tokenizer.decode(
            generated_ids.sequences[0],
            skip_special_tokens=True
        )
        
        print(f"✓ Generated: {generated_text}")
