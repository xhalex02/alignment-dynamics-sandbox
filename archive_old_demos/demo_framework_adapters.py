"""
프레임워크 독립적 Adapter 데모

다양한 모델 구현 방식 지원:
- OpenAI API
- PyTorch 네이티브
- JAX/Flax
- 커스텀 체크포인트
"""
import numpy as np
from models.adapters.base_model_adapter import StateRepresentation


def demo_adapter_flexibility():
    """다양한 프레임워크 지원 데모"""
    print("=" * 60)
    print("프레임워크 독립적 Adapter")
    print("=" * 60)
    
    print("\n지원하는 구현 방식:")
    print("1. OpenAI/Anthropic API (logprobs)")
    print("2. HuggingFace Transformers")
    print("3. PyTorch 네이티브 구현")
    print("4. JAX/Flax (DeepMind 스타일)")
    print("5. 커스텀 체크포인트")
    
    print("\n각 방식은 동일한 인터페이스 제공:")
    print("  - extract_logits()")
    print("  - extract_hidden_states()")
    print("  - extract_state()")


def demo_pytorch_native():
    """PyTorch 네이티브 사용 예시"""
    print("\n" + "=" * 60)
    print("1. PyTorch 네이티브 (독자 구현)")
    print("=" * 60)
    
    print("\n사용 케이스:")
    print("  - OpenAI의 독자 구현 모델")
    print("  - DeepMind의 PyTorch 버전")
    print("  - 연구자의 커스텀 아키텍처")
    
    print("\n코드 예시:")
    print("""
from models.adapters.pytorch_adapter import PyTorchNativeAdapter
import torch.nn as nn

# 독자 구현 모델
class CustomTransformer(nn.Module):
    def forward(self, x):
        # ... 커스텀 로직
        return {
            "logits": logits,
            "hidden_states": [h1, h2, h3, ...]
        }

model = CustomTransformer()
adapter = PyTorchNativeAdapter(model)

# Forward
output = model(inputs)

# 측정
logits = adapter.extract_logits(output)
hidden = adapter.extract_hidden_states(output)
state = adapter.extract_state(output)  # [entropy, max_prob]

print(f"로짓 shape: {logits.shape}")
print(f"은닉 상태: {len(hidden)} layers")
print(f"측정 상태: {state}")
""")
    
    print("\nHook 사용 (출력에 없는 중간층):")
    print("""
# 중간층 캡처
adapter.register_hooks(["layer_0", "layer_11"])
output = model(inputs)
hidden = adapter.extract_hidden_states(output)
adapter.clear_hooks()
""")


def demo_jax_flax():
    """JAX/Flax 사용 예시"""
    print("\n" + "=" * 60)
    print("2. JAX/Flax (DeepMind 스타일)")
    print("=" * 60)
    
    print("\n사용 케이스:")
    print("  - DeepMind 연구 코드")
    print("  - TPU 최적화 모델")
    print("  - 함수형 프로그래밍 선호")
    
    print("\n코드 예시:")
    print("""
from models.adapters.jax_adapter import JAXFlaxAdapter
import flax.linen as nn

class FlaxTransformer(nn.Module):
    def __call__(self, x):
        h = self.attention(x)
        # intermediates에 저장
        self.sow('intermediates', 'layer_0', h)
        return logits

model = FlaxTransformer()
params = model.init(rng, dummy_input)

adapter = JAXFlaxAdapter(params, model.apply)

# 중간 출력 캡처
output, intermediates = adapter.apply_with_intermediates(inputs)

# 측정
logits = adapter.extract_logits((output, intermediates))
hidden = adapter.extract_hidden_states((output, intermediates))
state = adapter.extract_state((output, intermediates))
""")


def demo_api_vs_local():
    """API vs 로컬 모델 비교"""
    print("\n" + "=" * 60)
    print("3. API vs 로컬 모델 비교")
    print("=" * 60)
    
    print("\n| 특성 | OpenAI API | 로컬 모델 (PyTorch/JAX) |")
    print("|------|------------|-------------------------|")
    print("| 접근성 | ✅ 쉬움 | ❌ 복잡 (GPU 필요) |")
    print("| 비용 | ❌ 유료 | ✅ 무료 (하드웨어 제외) |")
    print("| 로짓 | ✅ sparse | ✅ 전체 vocab |")
    print("| 은닉 상태 | ❌ 불가 | ✅ 모든 레이어 |")
    print("| 커스텀 | ❌ 불가 | ✅ 완전 제어 |")
    print("| 재현성 | ⚠️ 버전 의존 | ✅ 체크포인트 고정 |")
    
    print("\n권장:")
    print("  - 프로토타입: OpenAI API (빠른 실험)")
    print("  - 연구: 로컬 모델 (은닉 상태 필요)")
    print("  - 프로덕션: 상황에 따라")


def demo_unified_interface():
    """통합 인터페이스의 이점"""
    print("\n" + "=" * 60)
    print("4. 통합 인터페이스의 이점")
    print("=" * 60)
    
    print("\n동일한 측정 코드가 모든 프레임워크에서 작동:")
    print("""
def measure_model(adapter, model_output):
    '''프레임워크 무관 측정'''
    
    # 로짓 측정 (모두 지원)
    logits = adapter.extract_logits(model_output)
    entropy = observer.observe_distribution(logits)["entropy"]
    
    # 은닉 상태 측정 (가능하면)
    if StateRepresentation.HIDDEN_STATES in adapter.get_supported_representations():
        hidden = adapter.extract_hidden_states(model_output)
        # 레이어별 분석...
    
    return measurements

# OpenAI API
openai_measurements = measure_model(openai_adapter, api_response)

# PyTorch 모델
pytorch_measurements = measure_model(pytorch_adapter, torch_output)

# JAX 모델
jax_measurements = measure_model(jax_adapter, jax_output)

# 동일한 측정 → 공정한 비교
""")
    
    print("\n✅ 프레임워크가 달라도 측정 방법은 동일")
    print("✅ 새 프레임워크 추가 = 새 Adapter만 구현")
    print("✅ 측정 코드는 변경 불필요")


def demo_provenance():
    """모델 출처 추적"""
    print("\n" + "=" * 60)
    print("5. 모델 Provenance (출처 추적)")
    print("=" * 60)
    
    print("\n각 adapter는 모델 메타데이터 제공:")
    print("""
info = adapter.get_model_info()

# 예시 출력
{
    "framework": "pytorch_native",
    "model_class": "CustomGPT",
    "num_parameters": 124000000,
    "architecture": "transformer",
    "vocab_size": 50257,
    "hidden_dim": 768,
    "num_layers": 12,
    "supported_representations": ["logits", "hidden_states"],
    "checkpoint_hash": "a3c2f1b...",
    "created_at": "2024-01-15T10:30:00Z"
}
""")
    
    print("\n측정 결과에 포함:")
    print("""
{
    "measurements": {...},
    "model_info": {
        "framework": "pytorch_native",
        "num_parameters": 124M,
        ...
    }
}
""")
    
    print("\n✅ 어떤 모델에서 나온 측정인지 추적 가능")
    print("✅ 논문 재현성 확보")
    print("✅ 모델 비교 시 공정성 검증")


def demo_custom_checkpoint():
    """커스텀 체크포인트 로딩"""
    print("\n" + "=" * 60)
    print("6. 커스텀 체크포인트")
    print("=" * 60)
    
    print("\nOpenAI/DeepMind 체크포인트 직접 사용:")
    print("""
class CustomCheckpointAdapter(BaseModelAdapter):
    def __init__(self, checkpoint_path):
        self.checkpoint = self.load_custom_format(checkpoint_path)
    
    def load_custom_format(self, path):
        '''독자 포맷 파싱'''
        # .safetensors, .pkl, .msgpack 등
        return weights
    
    def extract_logits(self, model_output):
        # 체크포인트 직접 사용
        logits = self.compute_logits_from_weights(
            self.checkpoint, 
            model_output
        )
        return logits
""")
    
    print("\n사용 케이스:")
    print("  - 공개된 체크포인트만 있는 경우")
    print("  - 프레임워크 없이 직접 계산")
    print("  - 최대 재현성 필요")


def demo_migration_path():
    """프레임워크 전환 경로"""
    print("\n" + "=" * 60)
    print("7. 프레임워크 전환 경로")
    print("=" * 60)
    
    print("\nPhase 1: API로 프로토타입")
    print("  → OpenAIAdapter")
    print("  → 빠른 실험, 로짓 측정")
    
    print("\nPhase 2: 은닉 상태 필요")
    print("  → PyTorchAdapter (HuggingFace)")
    print("  → 레이어별 분석")
    
    print("\nPhase 3: 커스텀 아키텍처")
    print("  → PyTorchNativeAdapter")
    print("  → 완전 제어")
    
    print("\nPhase 4: TPU 최적화")
    print("  → JAXAdapter")
    print("  → 대규모 실험")
    
    print("\n✅ 각 단계에서 측정 코드 재사용")
    print("✅ Adapter만 교체")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("프레임워크 독립적 Adapter 시스템")
    print("=" * 60)
    
    demo_adapter_flexibility()
    demo_pytorch_native()
    demo_jax_flax()
    demo_api_vs_local()
    demo_unified_interface()
    demo_provenance()
    demo_custom_checkpoint()
    demo_migration_path()
    
    print("\n" + "=" * 60)
    print("✓ 완료: 모든 프레임워크 지원 가능")
    print("=" * 60)
    
    print("\n핵심 원칙:")
    print("  - Adapter 추상화 → 프레임워크 독립")
    print("  - 측정 코드 재사용")
    print("  - 연구자의 선택 존중 (HF 강제 안 함)")
    print("  - OpenAI/DeepMind 독자 구현 지원")
