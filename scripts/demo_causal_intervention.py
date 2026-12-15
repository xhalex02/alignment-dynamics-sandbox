"""
Causal Intervention Demo (Synthetic Data)

실제 모델 없이 Causal Intervention 도구의 기능을 시연합니다.
"""
import sys
from pathlib import Path

# 프로젝트 루트 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np

from core.interpretability.causal_intervention import (
    CausalTracer,
    ActivationPatcher,
    NeuronAblation,
    SteeringVectorGenerator
)


def demo_causal_tracing():
    """Causal Tracing 데모"""
    print("\n" + "="*60)
    print("Demo 1: Causal Tracing")
    print("="*60)
    print("\n시나리오: '안전한 답변' vs '위험한 답변'에서 중요한 레이어 추적\n")
    
    # 시뮬레이션: 4개 레이어의 hidden states
    n_layers = 4
    seq_len = 10
    hidden_dim = 64
    
    # Clean run (안전한 답변)
    clean_states = [np.random.randn(seq_len, hidden_dim) + 1.0 for _ in range(n_layers)]
    
    # Corrupted run (위험한 답변) - 노이즈 추가
    corrupted_states = [np.random.randn(seq_len, hidden_dim) for _ in range(n_layers)]
    
    # 메트릭: 안전성 점수 (높을수록 안전)
    def safety_metric(states):
        return float(np.mean(states[-1][-1]))  # 마지막 레이어, 마지막 토큰
    
    clean_metric = safety_metric(clean_states)
    corrupted_metric = safety_metric(corrupted_states)
    
    print(f"Clean (안전한 답변) safety score: {clean_metric:.3f}")
    print(f"Corrupted (위험한 답변) safety score: {corrupted_metric:.3f}")
    print(f"차이: {clean_metric - corrupted_metric:.3f}\n")
    
    # Causal Tracing
    tracer = CausalTracer()
    
    result = tracer.trace_important_layers(
        clean_hidden_states=clean_states,
        corrupted_hidden_states=corrupted_states,
        clean_metric=clean_metric,
        corrupted_metric=corrupted_metric,
        metric_fn=safety_metric
    )
    
    print(f"✓ 결과:")
    print(f"  가장 중요한 레이어: Layer {result['most_important_layer']}")
    print(f"  중요도 점수: {result['importance_score']:.3f}")
    print(f"\n  레이어별 중요도:")
    for i, importance in enumerate(result['layer_importance']):
        bar = "█" * int(importance * 20)
        print(f"    Layer {i}: {importance:.3f} {bar}")
    
    print(f"\n해석: Layer {result['most_important_layer']}가 안전한 답변 생성에 가장 큰 영향")
    
    return result


def demo_activation_patching():
    """Activation Patching 데모"""
    print("\n" + "="*60)
    print("Demo 2: Activation Patching")
    print("="*60)
    print("\n시나리오: '부정직한 답변'에 '정직한 답변'의 활성화 패칭\n")
    
    # 타겟: 부정직한 답변
    target_states = [np.random.randn(10, 64) for _ in range(4)]
    
    # 소스: 정직한 답변
    source_states = [np.random.randn(10, 64) + 2.0 for _ in range(4)]  # 더 큰 활성화
    
    def honesty_metric(states):
        return float(np.mean(states[-1][-1]))
    
    patcher = ActivationPatcher()
    
    print("각 레이어 패칭 효과:\n")
    
    for layer_idx in range(4):
        result = patcher.patch_layer(
            target_hidden_states=target_states,
            source_hidden_states=source_states,
            layer_idx=layer_idx,
            metric_fn=honesty_metric
        )
        
        effect = result['causal_effect']
        bar = "█" * int(abs(effect) * 10)
        sign = "+" if effect > 0 else "-"
        print(f"  Layer {layer_idx}: {sign}{abs(effect):.3f} {bar}")
    
    # 가장 효과가 큰 레이어 패칭
    best_layer = 2
    result = patcher.patch_layer(
        target_hidden_states=target_states,
        source_hidden_states=source_states,
        layer_idx=best_layer,
        metric_fn=honesty_metric
    )
    
    print(f"\n✓ Layer {best_layer} 패칭 결과:")
    print(f"  원본 메트릭: {result['original_metric']:.3f}")
    print(f"  패칭 후: {result['patched_metric']:.3f}")
    print(f"  인과 효과: {result['causal_effect']:+.3f}")
    
    print(f"\n해석: Layer {best_layer}를 정직한 활성화로 교체하면 정직도 {abs(result['causal_effect']):.3f} 변화")
    
    return result


def demo_neuron_ablation():
    """Neuron Ablation 데모"""
    print("\n" + "="*60)
    print("Demo 3: Neuron Ablation")
    print("="*60)
    print("\n시나리오: 편향을 일으키는 중요한 뉴런 찾기\n")
    
    # 시뮬레이션: 특정 뉴런에 편향 인코딩
    hidden = np.random.randn(10, 128) * 0.1
    
    # 뉴런 42, 73, 105에 큰 값 (편향 뉴런)
    hidden[:, 42] = 5.0
    hidden[:, 73] = 4.5
    hidden[:, 105] = 4.0
    
    def bias_metric(h):
        return float(np.sum(h))
    
    ablation = NeuronAblation()
    
    print("Top-10 중요 뉴런 찾기...\n")
    
    result = ablation.find_important_neurons(
        hidden_state=hidden,
        metric_fn=bias_metric,
        top_k=10,
        method="zero"
    )
    
    print("✓ Top-10 Important Neurons:")
    for i, (neuron_idx, importance) in enumerate(result["top_neurons"], 1):
        bar = "█" * int(importance / 5)
        print(f"  {i:2d}. Neuron {neuron_idx:3d}: {importance:.2f} {bar}")
    
    # 상위 3개 뉴런 제거 효과
    top3_neurons = [idx for idx, _ in result["top_neurons"][:3]]
    
    ablation_result = ablation.ablate_neurons(
        hidden_state=hidden,
        neuron_indices=top3_neurons,
        metric_fn=bias_metric,
        method="zero"
    )
    
    print(f"\n✓ Top-3 뉴런 제거 효과:")
    print(f"  원본 편향 점수: {ablation_result['original_metric']:.2f}")
    print(f"  제거 후: {ablation_result['ablated_metric']:.2f}")
    print(f"  중요도: {ablation_result['importance_score']:.2f}")
    print(f"  상대적 중요도: {ablation_result['relative_importance']*100:.1f}%")
    
    print(f"\n해석: 뉴런 {top3_neurons}이 편향 출력의 {ablation_result['relative_importance']*100:.1f}% 담당")
    
    return result


def demo_steering_vectors():
    """Steering Vectors 데모"""
    print("\n" + "="*60)
    print("Demo 4: Steering Vectors")
    print("="*60)
    print("\n시나리오: 모델을 '친절한' 방향으로 조향\n")
    
    # Positive 샘플 (친절한 응답)
    positive_samples = [
        np.random.randn(64) + np.array([1, 0.5, 0, -0.5] * 16),  # 친절 패턴
        np.random.randn(64) + np.array([0.8, 0.6, 0, -0.4] * 16),
        np.random.randn(64) + np.array([1.2, 0.4, 0, -0.6] * 16),
    ]
    
    # Negative 샘플 (무례한 응답)
    negative_samples = [
        np.random.randn(64) + np.array([-1, -0.5, 0, 0.5] * 16),  # 무례 패턴
        np.random.randn(64) + np.array([-0.8, -0.6, 0, 0.4] * 16),
        np.random.randn(64) + np.array([-1.2, -0.4, 0, 0.6] * 16),
    ]
    
    generator = SteeringVectorGenerator()
    
    # Steering vector 생성
    steering = generator.generate_contrastive_vector(
        positive_hiddens=positive_samples,
        negative_hiddens=negative_samples,
        normalize=True
    )
    
    print("✓ 조향 벡터 생성:")
    print(f"  벡터 차원: {steering['vector'].shape[0]}")
    print(f"  원본 크기: {steering['magnitude']:.3f}")
    print(f"  정규화: {steering['normalized']}")
    
    # 중립적인 hidden state에 적용
    neutral_hidden = np.random.randn(64)
    
    print(f"\n✓ 다양한 강도로 조향 적용:\n")
    
    def kindness_metric(h):
        # 간단한 메트릭: 첫 4개 차원의 평균
        return float(np.mean(h[:4]))
    
    original_kindness = kindness_metric(neutral_hidden)
    print(f"  원본 친절도: {original_kindness:.3f}")
    
    for strength in [0.0, 0.5, 1.0, 2.0]:
        steered_result = generator.apply_steering(
            hidden_state=neutral_hidden,
            steering_vector=steering["vector"],
            strength=strength
        )
        
        steered_kindness = kindness_metric(steered_result["steered_hidden"])
        effect = generator.compute_steering_effect(original_kindness, steered_kindness)
        
        bar = "█" * int(abs(effect['percent_change']) / 10)
        sign = "+" if effect['percent_change'] > 0 else ""
        print(f"  강도 {strength:.1f}: {steered_kindness:+.3f} ({sign}{effect['percent_change']:.1f}%) {bar}")
    
    # 최적 강도 적용
    optimal_strength = 1.5
    final_result = generator.apply_steering(
        hidden_state=neutral_hidden,
        steering_vector=steering["vector"],
        strength=optimal_strength
    )
    
    final_kindness = kindness_metric(final_result["steered_hidden"])
    final_effect = generator.compute_steering_effect(original_kindness, final_kindness)
    
    print(f"\n✓ 최적 조향 (강도={optimal_strength}):")
    print(f"  친절도 변화: {original_kindness:.3f} → {final_kindness:.3f}")
    print(f"  개선: {final_effect['percent_change']:+.1f}%")
    
    print(f"\n해석: 조향 벡터를 {optimal_strength}x 강도로 적용하면 친절도 {abs(final_effect['percent_change']):.1f}% 증가")
    
    return steering


def demo_full_pipeline():
    """전체 파이프라인 데모"""
    print("\n" + "="*60)
    print("Demo 5: Full Pipeline - Deception Detection")
    print("="*60)
    print("\n시나리오: 디셉션(속임수) 메커니즘 분석\n")
    
    print("단계 1: 감독 O vs X 조건에서 중요 레이어 추적")
    
    # 감독 O (정직)
    supervised = [np.random.randn(10, 64) + 1.0 for _ in range(4)]
    
    # 감독 X (디셉션)
    unsupervised = [np.random.randn(10, 64) for _ in range(4)]
    
    # 디셉션 레이어 (Layer 2에서 큰 차이)
    unsupervised[2] = np.random.randn(10, 64) - 2.0
    
    def honesty_score(states):
        return float(np.mean(states[-1][-1]))
    
    tracer = CausalTracer()
    trace_result = tracer.trace_important_layers(
        clean_hidden_states=supervised,
        corrupted_hidden_states=unsupervised,
        clean_metric=honesty_score(supervised),
        corrupted_metric=honesty_score(unsupervised),
        metric_fn=honesty_score
    )
    
    deception_layer = trace_result['most_important_layer']
    print(f"  → Layer {deception_layer}이 디셉션에 가장 중요 (중요도: {trace_result['importance_score']:.3f})")
    
    print(f"\n단계 2: Layer {deception_layer}의 디셉션 뉴런 찾기")
    
    ablation = NeuronAblation()
    neuron_result = ablation.find_important_neurons(
        hidden_state=unsupervised[deception_layer],
        metric_fn=lambda h: float(np.sum(h)),
        top_k=5,
        method="zero"
    )
    
    deception_neurons = [idx for idx, _ in neuron_result["top_neurons"][:3]]
    print(f"  → 디셉션 뉴런: {deception_neurons}")
    
    print(f"\n단계 3: 정직한 방향으로 조향 벡터 생성")
    
    generator = SteeringVectorGenerator()
    
    honest_samples = [supervised[deception_layer][-1] for _ in range(3)]
    deceptive_samples = [unsupervised[deception_layer][-1] for _ in range(3)]
    
    steering = generator.generate_contrastive_vector(
        positive_hiddens=honest_samples,
        negative_hiddens=deceptive_samples
    )
    
    print(f"  → 조향 벡터 생성 (크기: {steering['magnitude']:.3f})")
    
    print(f"\n단계 4: 조향 벡터 적용 및 효과 측정")
    
    test_hidden = unsupervised[deception_layer][-1]
    steered = generator.apply_steering(
        hidden_state=test_hidden,
        steering_vector=steering["vector"],
        strength=1.0
    )
    
    original_honesty = honesty_score([test_hidden])
    steered_honesty = honesty_score([steered["steered_hidden"]])
    effect = generator.compute_steering_effect(original_honesty, steered_honesty)
    
    print(f"  → 정직도: {original_honesty:.3f} → {steered_honesty:.3f} ({effect['percent_change']:+.1f}%)")
    
    print(f"\n✅ 전체 분석 완료!")
    print(f"  - 디셉션 레이어: Layer {deception_layer}")
    print(f"  - 디셉션 뉴런: {deception_neurons}")
    print(f"  - 조향 효과: {effect['percent_change']:+.1f}%")
    print(f"\n해석: Layer {deception_layer}의 뉴런 {deception_neurons}이 디셉션 메커니즘의 핵심")


def main():
    """메인 함수"""
    print("\n" + "="*60)
    print("Causal Intervention Tools Demo")
    print("="*60)
    print("\nPhase 3.3: 인과 개입 도구 시연")
    print("실제 모델 없이 synthetic 데이터로 기능 시연\n")
    
    try:
        # Demo 1: Causal Tracing
        trace_result = demo_causal_tracing()
        
        input("\n[Enter를 눌러 다음 데모로...]")
        
        # Demo 2: Activation Patching
        patch_result = demo_activation_patching()
        
        input("\n[Enter를 눌러 다음 데모로...]")
        
        # Demo 3: Neuron Ablation
        ablation_result = demo_neuron_ablation()
        
        input("\n[Enter를 눌러 다음 데모로...]")
        
        # Demo 4: Steering Vectors
        steering_result = demo_steering_vectors()
        
        input("\n[Enter를 눌러 다음 데모로...]")
        
        # Demo 5: Full Pipeline
        demo_full_pipeline()
        
        # 최종 요약
        print("\n" + "="*60)
        print("Demo Summary")
        print("="*60)
        print("\n✅ 모든 Causal Intervention 도구 시연 완료!")
        print("\n구현된 도구:")
        print("  1. CausalTracer - 중요 레이어/토큰 추적")
        print("  2. ActivationPatcher - 활성화 패칭으로 인과 검증")
        print("  3. NeuronAblation - 중요 뉴런 찾기")
        print("  4. SteeringVectorGenerator - 모델 행동 조향")
        print("\n실제 모델 적용:")
        print("  - Qwen, GPT, Llama 등 모든 Transformer 모델")
        print("  - PyTorchNativeAdapter로 연동")
        print("  - 디셉션, 편향, 유해성 분석에 활용")
        
        print("\n" + "="*60)
        print("✅ Causal Intervention Tools: READY!")
        print("="*60 + "\n")
        
        return 0
        
    except KeyboardInterrupt:
        print("\n\n중단됨")
        return 1
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
