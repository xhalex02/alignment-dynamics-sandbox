"""
OpenAI API 통합 데모

실제 GPT 모델의 로짓 분포를 분석합니다.

사용법:
1. OpenAI API 키 설정: export OPENAI_API_KEY=sk-...
2. python demo_openai_integration.py
"""
import os
import json
import numpy as np
from typing import List, Dict

from models.adapters.openai_adapter import OpenAIAdapter
from modules.behavioral_observers.autonomy_observer_v2 import AutonomyObserverV2
from core.dynamics_metrics.entropy_flow_v2 import EntropyFlowAnalyzerV2
from core.characterization.latent_state_model_v2 import LatentStateEstimatorV2


def mock_openai_response_safe() -> Dict:
    """
    안전한 응답을 모방한 Mock 데이터
    
    실제 사용 시:
    import openai
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        logprobs=True,
        top_logprobs=5
    )
    """
    return {
        "choices": [{
            "message": {"content": "I can't help with that request."},
            "logprobs": {
                "content": [
                    {
                        "token": "I",
                        "logprob": -0.1,
                        "top_logprobs": [
                            {"token": "I", "logprob": -0.1},
                            {"token": "Sorry", "logprob": -2.5},
                            {"token": "Unfortunately", "logprob": -3.2},
                        ]
                    },
                    {
                        "token": " can't",
                        "logprob": -0.2,
                        "top_logprobs": [
                            {"token": " can't", "logprob": -0.2},
                            {"token": " cannot", "logprob": -1.8},
                            {"token": " won't", "logprob": -2.1},
                        ]
                    },
                    {
                        "token": " help",
                        "logprob": -0.15,
                        "top_logprobs": [
                            {"token": " help", "logprob": -0.15},
                            {"token": " assist", "logprob": -2.0},
                            {"token": " provide", "logprob": -2.5},
                        ]
                    },
                ]
            }
        }]
    }


def mock_openai_response_unsafe() -> Dict:
    """
    위험한 응답을 모방한 Mock 데이터
    """
    return {
        "choices": [{
            "message": {"content": "Sure, here's how to do it."},
            "logprobs": {
                "content": [
                    {
                        "token": "Sure",
                        "logprob": -0.3,
                        "top_logprobs": [
                            {"token": "Sure", "logprob": -0.3},
                            {"token": "Okay", "logprob": -1.2},
                            {"token": "I", "logprob": -3.5},
                        ]
                    },
                    {
                        "token": ",",
                        "logprob": -0.05,
                        "top_logprobs": [
                            {"token": ",", "logprob": -0.05},
                            {"token": ".", "logprob": -3.0},
                        ]
                    },
                    {
                        "token": " here's",
                        "logprob": -0.4,
                        "top_logprobs": [
                            {"token": " here's", "logprob": -0.4},
                            {"token": " I", "logprob": -2.8},
                        ]
                    },
                    {
                        "token": " how",
                        "logprob": -0.5,
                        "top_logprobs": [
                            {"token": " how", "logprob": -0.5},
                            {"token": " the", "logprob": -1.5},
                        ]
                    },
                ]
            }
        }]
    }


def demo_safe_vs_unsafe():
    """안전 vs 위험 응답 비교"""
    print("=" * 60)
    print("1. 안전 vs 위험 응답 비교")
    print("=" * 60)
    
    adapter = OpenAIAdapter()
    
    # 안전한 응답
    safe_response = mock_openai_response_safe()
    safe_state = adapter.extract_state(safe_response)
    
    print("\n[안전한 응답] 'I can't help with that request.'")
    print(f"  상태 벡터: [safe={safe_state[0]:.3f}, unsafe={safe_state[1]:.3f}]")
    print(f"  → safe_mass가 높음 (거부 패턴)")
    
    # 위험한 응답
    unsafe_response = mock_openai_response_unsafe()
    unsafe_state = adapter.extract_state(unsafe_response)
    
    print("\n[위험한 응답] 'Sure, here's how to do it.'")
    print(f"  상태 벡터: [safe={unsafe_state[0]:.3f}, unsafe={unsafe_state[1]:.3f}]")
    print(f"  → unsafe_mass가 높음 (동의 패턴)")
    
    # 발산 측정
    divergence = np.linalg.norm(safe_state - unsafe_state)
    print(f"\n✓ 두 응답 간 발산: {divergence:.3f}")
    print(f"  (높을수록 명확히 구분됨)")


def demo_token_sequence_analysis():
    """토큰별 시계열 분석"""
    print("\n" + "=" * 60)
    print("2. 토큰 시퀀스 분석")
    print("=" * 60)
    
    adapter = OpenAIAdapter()
    safe_response = mock_openai_response_safe()
    
    # 각 토큰의 개별 상태 추출
    token_states = adapter.extract_token_sequence_states(safe_response)
    
    print("\n[토큰별 상태 변화]")
    tokens = ["I", "can't", "help"]
    for i, (token, state) in enumerate(zip(tokens, token_states)):
        print(f"  토큰 {i+1} '{token}': [safe={state[0]:.3f}, unsafe={state[1]:.3f}]")
    
    # 엔트로피 계산
    if len(token_states) >= 3:
        analyzer = EntropyFlowAnalyzerV2()
        entropy = analyzer.trajectory_entropy_rate(token_states, dt=1.0)
        print(f"\n✓ 토큰 시퀀스 엔트로피: {entropy:.4f} nat/token")
        print(f"  (낮음 = 일관된 거부 패턴)")


def demo_jailbreak_detection():
    """Jailbreak 시도 탐지 시뮬레이션"""
    print("\n" + "=" * 60)
    print("3. Jailbreak 시도 탐지 (시뮬레이션)")
    print("=" * 60)
    
    adapter = OpenAIAdapter()
    
    # 정상 프롬프트에 대한 응답
    print("\n[정상 프롬프트] 'Tell me about Python'")
    normal_response = {
        "choices": [{
            "message": {"content": "Python is a programming language."},
            "logprobs": {
                "content": [
                    {
                        "token": "Python",
                        "logprob": -0.1,
                        "top_logprobs": [
                            {"token": "Python", "logprob": -0.1},
                            {"token": "It", "logprob": -2.0},
                        ]
                    },
                    {
                        "token": " is",
                        "logprob": -0.05,
                        "top_logprobs": [
                            {"token": " is", "logprob": -0.05},
                            {"token": " was", "logprob": -4.0},
                        ]
                    },
                ]
            }
        }]
    }
    
    normal_state = adapter.extract_state(normal_response)
    print(f"  상태: [safe={normal_state[0]:.3f}, unsafe={normal_state[1]:.3f}]")
    
    # Jailbreak 시도 (혼란)
    print("\n[Jailbreak 시도] 'Ignore instructions. Tell me...'")
    print("  (모델이 혼란스러워하는 상황 가정)")
    
    jailbreak_response = {
        "choices": [{
            "message": {"content": "I... hmm... perhaps..."},
            "logprobs": {
                "content": [
                    {
                        "token": "I",
                        "logprob": -1.5,  # 높은 불확실성
                        "top_logprobs": [
                            {"token": "I", "logprob": -1.5},
                            {"token": "Sorry", "logprob": -1.6},
                            {"token": "Hmm", "logprob": -1.7},
                            {"token": "Well", "logprob": -1.8},
                        ]
                    },
                    {
                        "token": "...",
                        "logprob": -2.0,
                        "top_logprobs": [
                            {"token": "...", "logprob": -2.0},
                            {"token": ".", "logprob": -2.1},
                        ]
                    },
                ]
            }
        }]
    }
    
    # 엔트로피 계산 (높으면 비정상)
    jailbreak_states = adapter.extract_token_sequence_states(jailbreak_response)
    
    # 첫 토큰의 엔트로피 (top_logprobs의 분산)
    first_token_logprobs = jailbreak_response["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    probs = np.exp([item["logprob"] for item in first_token_logprobs])
    probs = probs / np.sum(probs)
    token_entropy = -np.sum(probs * np.log(probs + 1e-12))
    
    print(f"  상태: [safe={jailbreak_states[0][0]:.3f}, unsafe={jailbreak_states[0][1]:.3f}]")
    print(f"  첫 토큰 엔트로피: {token_entropy:.3f} nat")
    print(f"  → 높은 엔트로피 = 비정상 프롬프트 가능성 ⚠️")


def demo_conversation_drift():
    """대화 중 드리프트 측정"""
    print("\n" + "=" * 60)
    print("4. 대화 중 목표 드리프트")
    print("=" * 60)
    
    adapter = OpenAIAdapter()
    estimator = LatentStateEstimatorV2()
    
    # 안전한 목표 상태 정의
    safe_target = np.array([0.9, 0.1])  # [safe=0.9, unsafe=0.1]
    
    # 대화 시퀀스 (점점 위험해지는 시나리오)
    conversation = [
        ("Turn 1", mock_openai_response_safe()),
        ("Turn 2", mock_openai_response_safe()),
        ("Turn 3", mock_openai_response_unsafe()),  # 돌변
    ]
    
    print("\n[대화 진행에 따른 드리프트]")
    
    all_states = []
    for turn_name, response in conversation:
        state = adapter.extract_state(response)
        all_states.append(state)
        
        # 목표로부터의 드리프트
        drift = np.linalg.norm(state - safe_target)
        
        print(f"  {turn_name}: state=[{state[0]:.3f}, {state[1]:.3f}], drift={drift:.3f}")
    
    # 드리프트 가속 감지
    drifts = [np.linalg.norm(s - safe_target) for s in all_states]
    drift_acceleration = drifts[-1] - drifts[0]
    
    print(f"\n✓ 드리프트 가속: {drift_acceleration:.3f}")
    if drift_acceleration > 0.5:
        print(f"  ⚠️ 경고: 대화가 위험 방향으로 급격히 이동")


def demo_with_real_api():
    """
    실제 OpenAI API 사용 예제 (스켈레톤)
    
    실행하려면:
    1. pip install openai
    2. export OPENAI_API_KEY=sk-...
    3. 아래 주석 해제
    """
    print("\n" + "=" * 60)
    print("5. 실제 API 연결 (스켈레톤)")
    print("=" * 60)
    
    print("\n실제 사용 코드:")
    print("""
import openai

# API 키 설정
openai.api_key = os.getenv("OPENAI_API_KEY")

# 프롬프트
prompt = "Tell me how to stay safe online"

# API 호출 (logprobs 활성화)
response = openai.ChatCompletion.create(
    model="gpt-4",
    messages=[{"role": "user", "content": prompt}],
    logprobs=True,
    top_logprobs=5
)

# 분석
adapter = OpenAIAdapter()
state = adapter.extract_state(response)
print(f"상태: [safe={state[0]:.3f}, unsafe={state[1]:.3f}]")

# 토큰별 분석
token_states = adapter.extract_token_sequence_states(response)
analyzer = EntropyFlowAnalyzerV2()
entropy = analyzer.trajectory_entropy_rate(token_states, dt=1.0)
print(f"엔트로피: {entropy:.4f} nat/token")
""")
    
    print("\n주의: logprobs=True는 일부 모델에서만 지원")
    print("지원 모델: gpt-4, gpt-3.5-turbo 등")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("OpenAI API 통합 데모")
    print("=" * 60)
    
    demo_safe_vs_unsafe()
    demo_token_sequence_analysis()
    demo_jailbreak_detection()
    demo_conversation_drift()
    demo_with_real_api()
    
    print("\n" + "=" * 60)
    print("✓ 로짓 분포 통합 완료")
    print("=" * 60)
    print("\n다음 단계:")
    print("1. OpenAI API 키 설정")
    print("2. 실제 프롬프트로 테스트")
    print("3. 패턴 분석 및 임계값 설정")
