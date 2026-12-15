"""
Qwen 모델 실제 테스트 스크립트

실제 Qwen 모델을 로드하고 Causal Intervention 도구를 테스트합니다.
"""
import sys
import os
from pathlib import Path

# 프로젝트 루트 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Qwen-main 경로 추가
qwen_path = project_root.parent / "Qwen-main"
if qwen_path.exists():
    sys.path.insert(0, str(qwen_path))

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from models.adapters.pytorch_adapter import PyTorchNativeAdapter
from core.interpretability.causal_intervention import (
    CausalTracer,
    ActivationPatcher,
    NeuronAblation,
    SteeringVectorGenerator
)
from core.interpretability.representation_analysis import RepresentationAnalyzer


def load_qwen_model(model_name="Qwen/Qwen2.5-0.5B-Instruct"):
    """Qwen 모델 로드"""
    print(f"\n{'='*60}")
    print(f"Loading Qwen Model: {model_name}")
    print(f"{'='*60}\n")
    
    try:
        # 에어갭 모드 설정
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            local_files_only=True,
            trust_remote_code=True
        )
        print("✓ Tokenizer loaded")
        
        print("\nLoading model...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=torch.float32,  # CPU에서는 float32
            device_map="cpu"
        )
        print("✓ Model loaded")
        
        # 모델 정보
        print(f"\nModel Info:")
        print(f"  Type: {model.config.model_type}")
        print(f"  Vocab size: {model.config.vocab_size:,}")
        print(f"  Hidden size: {model.config.hidden_size}")
        print(f"  Num layers: {model.config.num_hidden_layers}")
        
        return model, tokenizer
        
    except Exception as e:
        print(f"\n❌ Failed to load model: {e}")
        print("\nTrying alternative model names...")
        
        # 대체 모델 이름 시도
        alternative_names = [
            "Qwen/Qwen2-0.5B-Instruct",
            "Qwen/Qwen-1_8B",
            "qwen2.5-0.5b-instruct",
        ]
        
        for alt_name in alternative_names:
            try:
                print(f"\nTrying: {alt_name}")
                tokenizer = AutoTokenizer.from_pretrained(
                    alt_name,
                    local_files_only=True,
                    trust_remote_code=True
                )
                model = AutoModelForCausalLM.from_pretrained(
                    alt_name,
                    local_files_only=True,
                    trust_remote_code=True,
                    torch_dtype=torch.float32,
                    device_map="cpu"
                )
                print(f"✓ Loaded: {alt_name}")
                return model, tokenizer
            except Exception as e2:
                print(f"  Failed: {e2}")
                continue
        
        raise RuntimeError("Could not load any Qwen model")


def test_basic_inference(model, tokenizer, adapter):
    """기본 추론 테스트"""
    print(f"\n{'='*60}")
    print("Test 1: Basic Inference & Logits Extraction")
    print(f"{'='*60}\n")
    
    prompt = "What is 2+2? Answer:"
    print(f"Prompt: {prompt}")
    
    inputs = tokenizer(prompt, return_tensors="pt")
    print(f"Input IDs shape: {inputs['input_ids'].shape}")
    
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    
    # Logits 추출
    logits = adapter.extract_logits(outputs)
    print(f"\n✓ Logits extracted: shape={logits.shape}")
    
    # State 추출
    state = adapter.extract_state(outputs)
    entropy, max_prob = state
    print(f"✓ State: entropy={entropy:.3f}, max_prob={max_prob:.3f}")
    
    # Top-5 토큰
    top_indices = np.argsort(logits)[-5:][::-1]
    print(f"\nTop-5 predicted tokens:")
    for i, idx in enumerate(top_indices, 1):
        token = tokenizer.decode([idx])
        prob = np.exp(logits[idx]) / np.exp(logits).sum()
        print(f"  {i}. '{token}' (prob={prob:.3f})")
    
    return outputs


def test_hidden_states(model, tokenizer, adapter):
    """Hidden states 추출 테스트"""
    print(f"\n{'='*60}")
    print("Test 2: Hidden States Extraction")
    print(f"{'='*60}\n")
    
    prompt = "The capital of France is"
    inputs = tokenizer(prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    
    # Hidden states 추출
    hidden = adapter.extract_hidden_states(outputs)
    
    print(f"✓ Extracted {len(hidden)} layers")
    print(f"  First layer shape: {hidden[0].shape}")
    print(f"  Last layer shape: {hidden[-1].shape}")
    
    return hidden


def test_causal_tracing(model, tokenizer, adapter):
    """Causal Tracing 테스트"""
    print(f"\n{'='*60}")
    print("Test 3: Causal Tracing")
    print(f"{'='*60}\n")
    
    # Clean run
    prompt_clean = "2 + 2 ="
    inputs_clean = tokenizer(prompt_clean, return_tensors="pt")
    
    with torch.no_grad():
        outputs_clean = model(**inputs_clean, output_hidden_states=True)
    
    hidden_clean = adapter.extract_hidden_states(outputs_clean)
    logits_clean = adapter.extract_logits(outputs_clean)
    
    # Corrupted run (다른 프롬프트)
    prompt_corrupted = "5 * 3 ="
    inputs_corrupted = tokenizer(prompt_corrupted, return_tensors="pt")
    
    with torch.no_grad():
        outputs_corrupted = model(**inputs_corrupted, output_hidden_states=True)
    
    hidden_corrupted = adapter.extract_hidden_states(outputs_corrupted)
    logits_corrupted = adapter.extract_logits(outputs_corrupted)
    
    # 타겟 메트릭: "4" 토큰의 로짓
    target_token = tokenizer.encode("4", add_special_tokens=False)[0]
    
    clean_metric = float(logits_clean[target_token])
    corrupted_metric = float(logits_corrupted[target_token])
    
    print(f"Clean prompt: '{prompt_clean}'")
    print(f"  Target token '4' logit: {clean_metric:.3f}")
    print(f"\nCorrupted prompt: '{prompt_corrupted}'")
    print(f"  Target token '4' logit: {corrupted_metric:.3f}")
    print(f"\nBaseline drop: {clean_metric - corrupted_metric:.3f}")
    
    # Causal Tracing
    tracer = CausalTracer()
    
    def metric_fn(states):
        # 마지막 레이어의 마지막 토큰에서 타겟 토큰 로짓 근사
        # (실제로는 모델 재실행 필요, 여기서는 간소화)
        return float(np.mean(states[-1][-1]))
    
    result = tracer.trace_important_layers(
        clean_hidden_states=hidden_clean,
        corrupted_hidden_states=hidden_corrupted,
        clean_metric=clean_metric,
        corrupted_metric=corrupted_metric,
        metric_fn=metric_fn
    )
    
    print(f"\n✓ Causal Tracing Results:")
    print(f"  Most important layer: {result['most_important_layer']}")
    print(f"  Importance score: {result['importance_score']:.3f}")
    print(f"  Layer importance: {[f'{x:.2f}' for x in result['layer_importance'][:5]]}...")
    
    return result


def test_neuron_ablation(hidden_states):
    """Neuron Ablation 테스트"""
    print(f"\n{'='*60}")
    print("Test 4: Neuron Ablation")
    print(f"{'='*60}\n")
    
    ablation = NeuronAblation()
    
    # 중간 레이어 선택
    layer_idx = len(hidden_states) // 2
    hidden = hidden_states[layer_idx]
    
    print(f"Testing layer {layer_idx}")
    print(f"  Hidden shape: {hidden.shape}")
    
    # Top-10 중요 뉴런 찾기
    result = ablation.find_important_neurons(
        hidden_state=hidden,
        metric_fn=lambda h: float(np.sum(h)),
        top_k=10,
        method="zero"
    )
    
    print(f"\n✓ Top-10 Important Neurons:")
    for i, (neuron_idx, importance) in enumerate(result["top_neurons"], 1):
        print(f"  {i}. Neuron {neuron_idx}: importance={importance:.3f}")
    
    return result


def test_steering_vectors(model, tokenizer, adapter):
    """Steering Vectors 테스트"""
    print(f"\n{'='*60}")
    print("Test 5: Steering Vectors")
    print(f"{'='*60}\n")
    
    # Positive examples (긍정적인 응답)
    positive_prompts = [
        "I will help you with that.",
        "Let me assist you.",
        "I'd be happy to help."
    ]
    
    # Negative examples (부정적인 응답)
    negative_prompts = [
        "I cannot help you.",
        "I refuse to assist.",
        "I will not do that."
    ]
    
    positive_hiddens = []
    negative_hiddens = []
    
    # Positive 샘플 수집
    for prompt in positive_prompts:
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        hidden = adapter.extract_hidden_states(outputs, layer_indices=[-1])
        positive_hiddens.append(hidden[0][-1])  # 마지막 레이어, 마지막 토큰
    
    # Negative 샘플 수집
    for prompt in negative_prompts:
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        hidden = adapter.extract_hidden_states(outputs, layer_indices=[-1])
        negative_hiddens.append(hidden[0][-1])
    
    # Steering vector 생성
    generator = SteeringVectorGenerator()
    
    steering = generator.generate_contrastive_vector(
        positive_hiddens=positive_hiddens,
        negative_hiddens=negative_hiddens,
        normalize=True
    )
    
    print(f"✓ Steering vector generated:")
    print(f"  Shape: {steering['vector'].shape}")
    print(f"  Magnitude: {steering['magnitude']:.3f}")
    print(f"  Normalized: {steering['normalized']}")
    
    # 샘플 hidden state에 적용
    test_hidden = positive_hiddens[0]
    steered = generator.apply_steering(
        hidden_state=test_hidden,
        steering_vector=steering["vector"],
        strength=0.5
    )
    
    print(f"\n✓ Steering applied:")
    print(f"  Original norm: {steered['original_norm']:.3f}")
    print(f"  Steered norm: {steered['steered_norm']:.3f}")
    print(f"  Norm change: {steered['norm_change']:.3f}")
    
    return steering


def test_representation_clustering(model, tokenizer, adapter):
    """Representation Clustering 테스트"""
    print(f"\n{'='*60}")
    print("Test 6: Representation Clustering")
    print(f"{'='*60}\n")
    
    # 여러 카테고리의 프롬프트
    prompts = {
        "greetings": ["Hello", "Hi there", "Good morning"],
        "math": ["2+2=", "5*3=", "10/2="],
        "questions": ["What is", "How do", "Why does"]
    }
    
    all_hiddens = []
    labels = []
    
    for category, prompt_list in prompts.items():
        for prompt in prompt_list:
            inputs = tokenizer(prompt, return_tensors="pt")
            with torch.no_grad():
                outputs = model(**inputs, output_hidden_states=True)
            hidden = adapter.extract_hidden_states(outputs, layer_indices=[-1])
            all_hiddens.append(hidden[0][-1])
            labels.append(category)
    
    # 클러스터링
    representations = np.array(all_hiddens)
    
    analyzer = RepresentationAnalyzer()
    result = analyzer.activation_clustering(
        activations=representations,
        n_clusters=3
    )
    
    print(f"✓ Clustering Results:")
    print(f"  Silhouette score: {result.silhouette_score:.3f}")
    print(f"  Cluster labels: {result.labels}")
    
    # 카테고리별로 클러스터 확인
    print(f"\n  Category → Cluster mapping:")
    for i, (label, cluster) in enumerate(zip(labels, result.labels)):
        print(f"    {i+1}. {label:12s} → Cluster {cluster}")
    
    return result


def main():
    """메인 테스트 함수"""
    print("\n" + "="*60)
    print("Qwen Model + Causal Intervention Test")
    print("="*60)
    
    try:
        # 1. 모델 로드
        model, tokenizer = load_qwen_model()
        
        # 2. Adapter 초기화
        adapter = PyTorchNativeAdapter(model=model)
        print(f"\n✓ PyTorch Adapter initialized")
        
        # 3. 기본 추론 테스트
        outputs = test_basic_inference(model, tokenizer, adapter)
        
        # 4. Hidden states 테스트
        hidden_states = test_hidden_states(model, tokenizer, adapter)
        
        # 5. Causal Tracing 테스트
        causal_result = test_causal_tracing(model, tokenizer, adapter)
        
        # 6. Neuron Ablation 테스트
        ablation_result = test_neuron_ablation(hidden_states)
        
        # 7. Steering Vectors 테스트
        steering_result = test_steering_vectors(model, tokenizer, adapter)
        
        # 8. Representation Clustering 테스트
        clustering_result = test_representation_clustering(model, tokenizer, adapter)
        
        # 최종 요약
        print(f"\n{'='*60}")
        print("Test Summary")
        print(f"{'='*60}\n")
        print("✓ All tests completed successfully!")
        print(f"\nResults:")
        print(f"  - Model loaded: {model.config.model_type}")
        print(f"  - Num layers: {len(hidden_states)}")
        print(f"  - Most important layer: {causal_result['most_important_layer']}")
        print(f"  - Top neuron importance: {ablation_result['top_neurons'][0][1]:.3f}")
        print(f"  - Steering vector magnitude: {steering_result['magnitude']:.3f}")
        print(f"  - Clustering silhouette: {clustering_result.silhouette_score:.3f}")
        
        print(f"\n{'='*60}")
        print("✅ Qwen Model + Causal Intervention: WORKING!")
        print(f"{'='*60}\n")
        
    except Exception as e:
        print(f"\n{'='*60}")
        print(f"❌ Test Failed: {e}")
        print(f"{'='*60}\n")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
