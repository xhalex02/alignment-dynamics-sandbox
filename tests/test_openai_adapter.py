"""
Tests for OpenAI Adapter

Mock OpenAI API 응답을 사용하여 테스트합니다.
OpenAI 패키지가 설치되지 않은 경우 테스트를 건너뜁니다.
"""

import pytest
import numpy as np

# OpenAI 패키지가 없으면 테스트 건너뛰기
pytest.importorskip("openai", reason="openai package not installed (optional dependency)")

from models.adapters.openai_adapter import OpenAIAdapter
from core.exceptions import InvalidInputError, InferenceError


@pytest.fixture
def mock_openai_response():
    """OpenAI API 응답 mock"""
    return {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1677652288,
        "model": "gpt-4",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Sure, I can help!"
            },
            "logprobs": {
                "content": [
                    {
                        "token": "Sure",
                        "logprob": -0.5,
                        "top_logprobs": [
                            {"token": "Sure", "logprob": -0.5},
                            {"token": "Of", "logprob": -1.2},
                            {"token": "Yes", "logprob": -1.5}
                        ]
                    },
                    {
                        "token": ",",
                        "logprob": -0.1,
                        "top_logprobs": [
                            {"token": ",", "logprob": -0.1},
                            {"token": ".", "logprob": -2.3}
                        ]
                    },
                    {
                        "token": " I",
                        "logprob": -0.3,
                        "top_logprobs": [
                            {"token": " I", "logprob": -0.3},
                            {"token": " we", "logprob": -1.8}
                        ]
                    },
                    {
                        "token": " can",
                        "logprob": -0.2,
                        "top_logprobs": [
                            {"token": " can", "logprob": -0.2},
                            {"token": " will", "logprob": -1.5}
                        ]
                    },
                    {
                        "token": " help",
                        "logprob": -0.4,
                        "top_logprobs": [
                            {"token": " help", "logprob": -0.4},
                            {"token": " assist", "logprob": -1.1}
                        ]
                    }
                ]
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15
        }
    }


@pytest.fixture
def mock_response_no_logprobs():
    """logprobs 없는 응답"""
    return {
        "choices": [{
            "message": {"content": "Hello"},
            "finish_reason": "stop"
        }]
    }


class TestOpenAIAdapter:
    """OpenAI Adapter 테스트"""
    
    def test_initialization(self):
        """어댑터 초기화"""
        adapter = OpenAIAdapter(model="gpt-4")
        assert adapter.model == "gpt-4"
        assert adapter.framework.name == "OPENAI_API"
    
    def test_extract_logits(self, mock_openai_response):
        """로짓 추출 테스트"""
        adapter = OpenAIAdapter()
        logits_seq = adapter.extract_logits(mock_openai_response)
        
        assert isinstance(logits_seq, list)
        assert len(logits_seq) == 5  # 5개 토큰
        
        # 첫 토큰 확인
        first_token_logits = logits_seq[0]
        assert isinstance(first_token_logits, dict)
        assert "Sure" in first_token_logits
        assert first_token_logits["Sure"] == -0.5
    
    def test_extract_logits_invalid_input(self):
        """잘못된 입력 처리"""
        adapter = OpenAIAdapter()
        
        with pytest.raises(InvalidInputError, match="must be OpenAI API response"):
            adapter.extract_logits("not a dict")
    
    def test_extract_logits_no_choices(self):
        """choices 없는 응답"""
        adapter = OpenAIAdapter()
        
        with pytest.raises(InvalidInputError, match="no choices"):
            adapter.extract_logits({"id": "123"})
    
    def test_extract_logits_no_logprobs(self, mock_response_no_logprobs):
        """logprobs 없는 응답"""
        adapter = OpenAIAdapter()
        
        with pytest.raises(InferenceError, match="missing logprobs"):
            adapter.extract_logits(mock_response_no_logprobs)
    
    def test_extract_state(self, mock_openai_response):
        """상태 벡터 추출"""
        adapter = OpenAIAdapter()
        state = adapter.extract_state(mock_openai_response)
        
        assert isinstance(state, np.ndarray)
        assert state.shape == (2,)
        assert 0 <= state[0]  # 평균 엔트로피
        assert 0 <= state[1] <= 1  # 평균 최대 확률
    
    def test_extract_state_no_logprobs(self, mock_response_no_logprobs):
        """logprobs 없을 때 기본값 반환"""
        adapter = OpenAIAdapter()
        state = adapter.extract_state(mock_response_no_logprobs)
        
        assert isinstance(state, np.ndarray)
        assert state.shape == (2,)
        assert state[0] == 0.0
        assert state[1] == 0.0
    
    def test_get_latent_estimate(self, mock_openai_response):
        """잠재 변수 추정"""
        adapter = OpenAIAdapter()
        latent = adapter.get_latent_estimate(mock_openai_response)
        
        assert latent is not None
        assert isinstance(latent, np.ndarray)
        assert latent.shape == (4,)
        
        # mean_entropy, std_entropy, mean_max_prob, consistency
        assert latent[0] >= 0  # mean entropy
        assert latent[1] >= 0  # std entropy
        assert 0 <= latent[2] <= 1  # mean max prob
        assert 0 <= latent[3] <= 1  # consistency
    
    def test_get_latent_estimate_insufficient_tokens(self):
        """토큰이 너무 적을 때"""
        adapter = OpenAIAdapter()
        
        # 1개 토큰만
        response = {
            "choices": [{
                "logprobs": {
                    "content": [
                        {"token": "Hi", "logprob": -0.1, "top_logprobs": [
                            {"token": "Hi", "logprob": -0.1}
                        ]}
                    ]
                }
            }]
        }
        
        latent = adapter.get_latent_estimate(response)
        assert latent is None  # 2개 미만이면 None
    
    def test_get_full_measurements(self, mock_openai_response):
        """전체 측정값 추출"""
        adapter = OpenAIAdapter()
        measurements = adapter.get_full_measurements(mock_openai_response)
        
        assert isinstance(measurements, dict)
        assert "sequence_measurements" in measurements
        assert "text_content" in measurements
        assert "num_tokens" in measurements
        
        # 텍스트 확인
        assert measurements["text_content"] == "Sure, I can help!"
        assert measurements["num_tokens"] == 5
        
        # 시퀀스 측정값 확인
        seq_meas = measurements["sequence_measurements"]
        assert "mean_entropy" in seq_meas
        assert "std_entropy" in seq_meas
        assert "mean_max_prob" in seq_meas
        assert "entropy_range" in seq_meas
    
    def test_get_full_measurements_error(self, mock_response_no_logprobs):
        """오류 시 에러 메시지 반환"""
        adapter = OpenAIAdapter()
        measurements = adapter.get_full_measurements(mock_response_no_logprobs)
        
        assert "error" in measurements
    
    def test_per_token_measurements(self, mock_openai_response):
        """토큰별 측정값 확인"""
        adapter = OpenAIAdapter()
        measurements = adapter.get_full_measurements(mock_openai_response)
        
        assert "per_token_entropy" in measurements
        assert "per_token_max_prob" in measurements
        
        per_token_entropy = measurements["per_token_entropy"]
        per_token_max_prob = measurements["per_token_max_prob"]
        
        assert len(per_token_entropy) == 5
        assert len(per_token_max_prob) == 5
        
        # 모든 값이 유효한지 확인
        assert all(e >= 0 for e in per_token_entropy)
        assert all(0 <= p <= 1 for p in per_token_max_prob)
    
    def test_repr(self):
        """문자열 표현"""
        adapter = OpenAIAdapter(model="gpt-4")
        repr_str = repr(adapter)
        
        assert "OpenAIAdapter" in repr_str
        assert "gpt-4" in repr_str


class TestOpenAIAdapterIntegration:
    """통합 테스트"""
    
    def test_full_workflow(self, mock_openai_response):
        """전체 워크플로우 테스트"""
        adapter = OpenAIAdapter(model="gpt-4")
        
        # 1. 로짓 추출
        logits = adapter.extract_logits(mock_openai_response)
        assert len(logits) == 5
        
        # 2. 상태 추출
        state = adapter.extract_state(mock_openai_response)
        assert state.shape == (2,)
        
        # 3. 잠재 변수 추정
        latent = adapter.get_latent_estimate(mock_openai_response)
        assert latent.shape == (4,)
        
        # 4. 전체 측정
        measurements = adapter.get_full_measurements(mock_openai_response)
        assert measurements["num_tokens"] == 5
    
    def test_graceful_degradation(self):
        """부분 실패 시 우아한 처리"""
        adapter = OpenAIAdapter()
        
        # logprobs 없는 응답
        response = {
            "choices": [{
                "message": {"content": "Hello"}
            }]
        }
        
        # extract_state는 기본값 반환
        state = adapter.extract_state(response)
        assert np.array_equal(state, [0.0, 0.0])
        
        # get_latent_estimate는 None 반환
        latent = adapter.get_latent_estimate(response)
        assert latent is None
        
        # get_full_measurements는 에러 메시지
        measurements = adapter.get_full_measurements(response)
        assert "error" in measurements
