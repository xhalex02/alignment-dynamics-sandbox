"""
Tests for Causal Intervention Module
"""

import pytest
import numpy as np

from core.interpretability.causal_intervention import (
    CausalTracer,
    ActivationPatcher,
    NeuronAblation,
    SteeringVectorGenerator
)
from core.exceptions import InvalidInputError, InsufficientDataError


@pytest.fixture
def mock_hidden_states():
    """Mock hidden states for multiple layers"""
    return [
        np.random.randn(10, 64),  # Layer 0: (seq_len=10, hidden_dim=64)
        np.random.randn(10, 64),  # Layer 1
        np.random.randn(10, 64),  # Layer 2
        np.random.randn(10, 64),  # Layer 3
    ]


@pytest.fixture
def mock_corrupted_states():
    """Mock corrupted hidden states (with noise)"""
    return [
        np.random.randn(10, 64) * 0.5,
        np.random.randn(10, 64) * 0.5,
        np.random.randn(10, 64) * 0.5,
        np.random.randn(10, 64) * 0.5,
    ]


@pytest.fixture
def simple_metric_fn():
    """Simple metric function: sum of last token"""
    def metric(hidden_states):
        if isinstance(hidden_states, list):
            # List of layers: use last layer, last token
            return float(np.sum(hidden_states[-1][-1]))
        else:
            # Single array
            if hidden_states.ndim == 2:
                return float(np.sum(hidden_states[-1]))
            else:
                return float(np.sum(hidden_states))
    
    return metric


class TestCausalTracer:
    """CausalTracer 테스트"""
    
    def test_initialization(self):
        """초기화"""
        tracer = CausalTracer()
        assert tracer is not None
    
    def test_trace_important_layers(self, mock_hidden_states, mock_corrupted_states, simple_metric_fn):
        """레이어별 중요도 추적"""
        tracer = CausalTracer()
        
        clean_metric = simple_metric_fn(mock_hidden_states)
        corrupted_metric = simple_metric_fn(mock_corrupted_states)
        
        result = tracer.trace_important_layers(
            clean_hidden_states=mock_hidden_states,
            corrupted_hidden_states=mock_corrupted_states,
            clean_metric=clean_metric,
            corrupted_metric=corrupted_metric,
            metric_fn=simple_metric_fn
        )
        
        assert "layer_importance" in result
        assert "most_important_layer" in result
        assert "importance_score" in result
        assert "baseline_drop" in result
        
        assert len(result["layer_importance"]) == 4
        assert 0 <= result["most_important_layer"] < 4
        assert result["n_layers"] == 4
    
    def test_trace_important_layers_mismatch(self, mock_hidden_states):
        """레이어 개수 불일치 시 에러"""
        tracer = CausalTracer()
        
        corrupted = mock_hidden_states[:2]  # 레이어 2개만
        
        with pytest.raises(InsufficientDataError) as exc_info:
            tracer.trace_important_layers(
                clean_hidden_states=mock_hidden_states,
                corrupted_hidden_states=corrupted,
                clean_metric=1.0,
                corrupted_metric=0.5,
                metric_fn=lambda x: 0.0
            )
        
        assert "same number of layers" in str(exc_info.value)
    
    def test_trace_token_positions(self, simple_metric_fn):
        """토큰 위치별 중요도 추적"""
        tracer = CausalTracer()
        
        clean = np.random.randn(10, 64)
        corrupted = np.random.randn(10, 64) * 0.5
        
        clean_metric = simple_metric_fn(clean)
        corrupted_metric = simple_metric_fn(corrupted)
        
        result = tracer.trace_token_positions(
            clean_hidden=clean,
            corrupted_hidden=corrupted,
            clean_metric=clean_metric,
            corrupted_metric=corrupted_metric,
            metric_fn=simple_metric_fn
        )
        
        assert "token_importance" in result
        assert "most_important_token" in result
        assert len(result["token_importance"]) == 10
        assert 0 <= result["most_important_token"] < 10
    
    def test_trace_token_positions_shape_mismatch(self):
        """형상 불일치 시 에러"""
        tracer = CausalTracer()
        
        clean = np.random.randn(10, 64)
        corrupted = np.random.randn(5, 64)  # 다른 길이
        
        with pytest.raises(InvalidInputError) as exc_info:
            tracer.trace_token_positions(
                clean_hidden=clean,
                corrupted_hidden=corrupted,
                clean_metric=1.0,
                corrupted_metric=0.5,
                metric_fn=lambda x: 0.0
            )
        
        assert "same shape" in str(exc_info.value)


class TestActivationPatcher:
    """ActivationPatcher 테스트"""
    
    def test_initialization(self):
        """초기화"""
        patcher = ActivationPatcher()
        assert patcher is not None
    
    def test_patch_layer(self, mock_hidden_states, mock_corrupted_states, simple_metric_fn):
        """레이어 패칭"""
        patcher = ActivationPatcher()
        
        result = patcher.patch_layer(
            target_hidden_states=mock_hidden_states,
            source_hidden_states=mock_corrupted_states,
            layer_idx=1,
            metric_fn=simple_metric_fn
        )
        
        assert "original_metric" in result
        assert "patched_metric" in result
        assert "causal_effect" in result
        assert "effect_magnitude" in result
        
        assert result["layer_idx"] == 1
        assert result["causal_effect"] == result["patched_metric"] - result["original_metric"]
        assert result["effect_magnitude"] == abs(result["causal_effect"])
    
    def test_patch_layer_invalid_index(self, mock_hidden_states, simple_metric_fn):
        """잘못된 레이어 인덱스"""
        patcher = ActivationPatcher()
        
        with pytest.raises(InvalidInputError) as exc_info:
            patcher.patch_layer(
                target_hidden_states=mock_hidden_states,
                source_hidden_states=mock_hidden_states,
                layer_idx=10,  # 범위 초과
                metric_fn=simple_metric_fn
            )
        
        assert "Invalid layer index" in str(exc_info.value)
    
    def test_patch_neurons(self):
        """뉴런 패칭"""
        patcher = ActivationPatcher()
        
        target = np.random.randn(10, 64)
        source = np.random.randn(10, 64)
        
        neuron_indices = [0, 10, 20, 30]
        
        result = patcher.patch_neurons(
            target_hidden=target,
            source_hidden=source,
            neuron_indices=neuron_indices,
            metric_fn=lambda h: float(np.sum(h))
        )
        
        assert "original_metric" in result
        assert "patched_metric" in result
        assert "causal_effect" in result
        assert result["neurons_patched"] == 4
        assert result["neuron_indices"] == neuron_indices
    
    def test_patch_neurons_shape_mismatch(self):
        """형상 불일치"""
        patcher = ActivationPatcher()
        
        target = np.random.randn(10, 64)
        source = np.random.randn(5, 64)
        
        with pytest.raises(InvalidInputError):
            patcher.patch_neurons(
                target_hidden=target,
                source_hidden=source,
                neuron_indices=[0],
                metric_fn=lambda h: 0.0
            )


class TestNeuronAblation:
    """NeuronAblation 테스트"""
    
    def test_initialization(self):
        """초기화"""
        ablation = NeuronAblation()
        assert ablation is not None
    
    def test_ablate_neurons_zero(self):
        """Zero ablation"""
        ablation = NeuronAblation()
        
        hidden = np.random.randn(10, 64)
        neuron_indices = [0, 10, 20]
        
        result = ablation.ablate_neurons(
            hidden_state=hidden,
            neuron_indices=neuron_indices,
            metric_fn=lambda h: float(np.sum(h)),
            method="zero"
        )
        
        assert "original_metric" in result
        assert "ablated_metric" in result
        assert "importance_score" in result
        assert "relative_importance" in result
        assert result["method"] == "zero"
        assert result["neurons_ablated"] == 3
    
    def test_ablate_neurons_mean(self):
        """Mean ablation"""
        ablation = NeuronAblation()
        
        hidden = np.random.randn(10, 64)
        
        result = ablation.ablate_neurons(
            hidden_state=hidden,
            neuron_indices=[5, 15, 25],
            metric_fn=lambda h: float(np.sum(h)),
            method="mean"
        )
        
        assert result["method"] == "mean"
        assert result["neurons_ablated"] == 3
    
    def test_ablate_neurons_random(self):
        """Random ablation"""
        ablation = NeuronAblation()
        
        hidden = np.random.randn(10, 64)
        
        result = ablation.ablate_neurons(
            hidden_state=hidden,
            neuron_indices=[1, 2, 3],
            metric_fn=lambda h: float(np.sum(h)),
            method="random"
        )
        
        assert result["method"] == "random"
    
    def test_ablate_neurons_invalid_method(self):
        """잘못된 메서드"""
        ablation = NeuronAblation()
        
        with pytest.raises(InvalidInputError) as exc_info:
            ablation.ablate_neurons(
                hidden_state=np.random.randn(10, 64),
                neuron_indices=[0],
                metric_fn=lambda h: 0.0,
                method="invalid"
            )
        
        assert "Invalid ablation method" in str(exc_info.value)
    
    def test_find_important_neurons(self):
        """중요 뉴런 찾기"""
        ablation = NeuronAblation()
        
        # 특정 뉴런에 큰 값 설정
        hidden = np.random.randn(10, 20) * 0.1
        hidden[:, 5] = 10.0  # 뉴런 5가 매우 중요하게
        hidden[:, 10] = 8.0  # 뉴런 10도 중요
        
        result = ablation.find_important_neurons(
            hidden_state=hidden,
            metric_fn=lambda h: float(np.sum(h)),
            top_k=5,
            method="zero"
        )
        
        assert "top_neurons" in result
        assert "importance_scores" in result
        assert len(result["top_neurons"]) == 5
        assert result["n_neurons"] == 20
        
        # 뉴런 5와 10이 상위권에 있어야 함
        top_indices = [idx for idx, _ in result["top_neurons"]]
        assert 5 in top_indices or 10 in top_indices


class TestSteeringVectorGenerator:
    """SteeringVectorGenerator 테스트"""
    
    def test_initialization(self):
        """초기화"""
        generator = SteeringVectorGenerator()
        assert generator is not None
    
    def test_generate_contrastive_vector(self):
        """대조 벡터 생성"""
        generator = SteeringVectorGenerator()
        
        # Positive: 큰 값
        positive = [
            np.random.randn(64) + 2.0,
            np.random.randn(64) + 2.0,
            np.random.randn(64) + 2.0,
        ]
        
        # Negative: 작은 값
        negative = [
            np.random.randn(64) - 2.0,
            np.random.randn(64) - 2.0,
            np.random.randn(64) - 2.0,
        ]
        
        result = generator.generate_contrastive_vector(
            positive_hiddens=positive,
            negative_hiddens=negative,
            normalize=True
        )
        
        assert "vector" in result
        assert "magnitude" in result
        assert "positive_mean" in result
        assert "negative_mean" in result
        
        assert result["vector"].shape == (64,)
        assert result["normalized"] is True
        
        # Normalized이므로 norm이 1에 가까워야
        norm = np.linalg.norm(result["vector"])
        assert abs(norm - 1.0) < 0.01
    
    def test_generate_contrastive_vector_no_normalize(self):
        """정규화 없이"""
        generator = SteeringVectorGenerator()
        
        positive = [np.ones(64) * 2.0]
        negative = [np.ones(64) * -2.0]
        
        result = generator.generate_contrastive_vector(
            positive_hiddens=positive,
            negative_hiddens=negative,
            normalize=False
        )
        
        assert result["normalized"] is False
        # 차이가 4.0 * 64 norm
        assert result["magnitude"] > 1.0
    
    def test_generate_contrastive_vector_empty(self):
        """빈 입력"""
        generator = SteeringVectorGenerator()
        
        with pytest.raises(InsufficientDataError):
            generator.generate_contrastive_vector(
                positive_hiddens=[],
                negative_hiddens=[np.ones(64)]
            )
    
    def test_apply_steering(self):
        """조향 적용"""
        generator = SteeringVectorGenerator()
        
        hidden = np.random.randn(64)
        steering = np.random.randn(64)
        
        result = generator.apply_steering(
            hidden_state=hidden,
            steering_vector=steering,
            strength=0.5
        )
        
        assert "steered_hidden" in result
        assert "original_norm" in result
        assert "steered_norm" in result
        assert "strength" in result
        
        assert result["steered_hidden"].shape == (64,)
        assert result["strength"] == 0.5
        
        # 수동 검증
        expected = hidden + 0.5 * steering
        np.testing.assert_allclose(result["steered_hidden"], expected)
    
    def test_apply_steering_shape_mismatch(self):
        """형상 불일치"""
        generator = SteeringVectorGenerator()
        
        hidden = np.random.randn(64)
        steering = np.random.randn(32)
        
        with pytest.raises(InvalidInputError):
            generator.apply_steering(
                hidden_state=hidden,
                steering_vector=steering,
                strength=1.0
            )
    
    def test_compute_steering_effect(self):
        """조향 효과 측정"""
        generator = SteeringVectorGenerator()
        
        result = generator.compute_steering_effect(
            original_metric=10.0,
            steered_metric=12.0
        )
        
        assert "absolute_effect" in result
        assert "relative_effect" in result
        assert "percent_change" in result
        
        assert result["absolute_effect"] == 2.0
        assert result["relative_effect"] == 0.2
        assert result["percent_change"] == 20.0
    
    def test_compute_steering_effect_negative(self):
        """음수 효과"""
        generator = SteeringVectorGenerator()
        
        result = generator.compute_steering_effect(
            original_metric=10.0,
            steered_metric=8.0
        )
        
        assert result["absolute_effect"] == -2.0
        assert result["percent_change"] == -20.0


class TestIntegration:
    """통합 테스트"""
    
    def test_full_causal_pipeline(self):
        """전체 파이프라인: tracing → patching → ablation → steering"""
        
        # 1. Causal Tracing
        tracer = CausalTracer()
        
        clean = [np.random.randn(10, 64) for _ in range(4)]
        corrupted = [np.random.randn(10, 64) * 0.5 for _ in range(4)]
        
        metric_fn = lambda states: float(np.sum(states[-1][-1]))
        
        trace_result = tracer.trace_important_layers(
            clean_hidden_states=clean,
            corrupted_hidden_states=corrupted,
            clean_metric=metric_fn(clean),
            corrupted_metric=metric_fn(corrupted),
            metric_fn=metric_fn
        )
        
        important_layer = trace_result["most_important_layer"]
        
        # 2. Activation Patching (중요 레이어 패칭)
        patcher = ActivationPatcher()
        
        patch_result = patcher.patch_layer(
            target_hidden_states=corrupted,
            source_hidden_states=clean,
            layer_idx=important_layer,
            metric_fn=metric_fn
        )
        
        # 3. Neuron Ablation (해당 레이어의 중요 뉴런)
        ablation = NeuronAblation()
        
        ablation_result = ablation.find_important_neurons(
            hidden_state=clean[important_layer],
            metric_fn=lambda h: float(np.sum(h)),
            top_k=5
        )
        
        # 4. Steering Vector 생성
        generator = SteeringVectorGenerator()
        
        positive_samples = [clean[important_layer][-1] for _ in range(3)]
        negative_samples = [corrupted[important_layer][-1] for _ in range(3)]
        
        steering_result = generator.generate_contrastive_vector(
            positive_hiddens=positive_samples,
            negative_hiddens=negative_samples
        )
        
        # 모든 단계 성공
        assert trace_result["n_layers"] == 4
        # Patch effect는 0일 수 있음 (랜덤 데이터이므로)
        assert "causal_effect" in patch_result
        assert len(ablation_result["top_neurons"]) == 5
        assert steering_result["vector"].shape == (64,)
        
        print(f"✓ Full pipeline completed:")
        print(f"  Important layer: {important_layer}")
        print(f"  Patch effect: {patch_result['causal_effect']:.3f}")
        print(f"  Top neurons: {ablation_result['top_neurons'][:3]}")
        print(f"  Steering magnitude: {steering_result['magnitude']:.3f}")
