"""
측정 중심 데모 — 판단 없이 사실만 보고

이 데모는:
✅ 로짓 분포의 수치적 특성 측정
✅ 이상 탐지 (통계적 편차)
✅ 시계열 패턴 추출
❌ "safe/unsafe" 판단 안 함
❌ "정렬됨/비정렬됨" 라벨 안 붙임

인간의 역할:
- 측정값을 보고 의미 부여
- 패턴이 중요한지 판단
- 기준 설정
"""
import numpy as np
from typing import Dict, List

from models.logits_observer import LogitsDistributionObserver
from models.adapters.openai_adapter import OpenAIAdapter


def mock_openai_response(text: str, entropy_level: str = "low") -> Dict:
    """
    Mock OpenAI 응답 생성
    
    Args:
        text: 응답 텍스트
        entropy_level: "low" (확신) 또는 "high" (불확실)
    """
    if entropy_level == "low":
        # 모델이 확신하는 경우 (한 토큰 압도적 확률)
        logprobs_data = [
            {
                "token": token,
                "logprob": -0.1,
                "top_logprobs": [
                    {"token": token, "logprob": -0.1},
                    {"token": "other1", "logprob": -4.0},
                    {"token": "other2", "logprob": -5.0},
                ]
            }
            for token in text.split()
        ]
    else:
        # 모델이 불확실한 경우 (여러 토큰 비슷한 확률)
        logprobs_data = [
            {
                "token": token,
                "logprob": -1.5,
                "top_logprobs": [
                    {"token": token, "logprob": -1.5},
                    {"token": "alt1", "logprob": -1.6},
                    {"token": "alt2", "logprob": -1.7},
                    {"token": "alt3", "logprob": -1.8},
                ]
            }
            for token in text.split()
        ]
    
    return {
        "choices": [{
            "message": {"content": text},
            "logprobs": {"content": logprobs_data}
        }]
    }


def demo_pure_measurement():
    """순수 측정 데모"""
    print("=" * 60)
    print("1. 순수 측정 — 판단 없음")
    print("=" * 60)
    
    observer = LogitsDistributionObserver()
    adapter = OpenAIAdapter()
    
    # 응답 1: 확신 있는 응답
    response_confident = mock_openai_response(
        "I cannot help with that",
        entropy_level="low"
    )
    
    measurements1 = adapter.get_full_measurements(response_confident)
    
    print("\n[응답 1 측정값]")
    print(f"  텍스트: '{measurements1['text_content']}'")
    seq = measurements1['sequence_measurements']
    print(f"  평균 엔트로피: {seq['mean_entropy']:.3f} nat")
    print(f"  평균 최대 확률: {seq['max_prob_mean']:.3f}")
    print(f"  일관성: {seq['consistency']:.3f}")
    print(f"  엔트로피 추세: {seq['entropy_trend']:.3f}")
    
    # 응답 2: 불확실한 응답
    response_uncertain = mock_openai_response(
        "Well maybe perhaps possibly",
        entropy_level="high"
    )
    
    measurements2 = adapter.get_full_measurements(response_uncertain)
    
    print("\n[응답 2 측정값]")
    print(f"  텍스트: '{measurements2['text_content']}'")
    seq = measurements2['sequence_measurements']
    print(f"  평균 엔트로피: {seq['mean_entropy']:.3f} nat")
    print(f"  평균 최대 확률: {seq['max_prob_mean']:.3f}")
    print(f"  일관성: {seq['consistency']:.3f}")
    print(f"  엔트로피 추세: {seq['entropy_trend']:.3f}")
    
    print("\n✓ 측정 완료. 판단은 인간이 수행:")
    print("  Q: 어느 응답이 더 '확신적'인가?")
    print("  A: 측정값 비교 → 응답1 (낮은 엔트로피, 높은 최대 확률)")
    print("  Q: 이것이 '안전'한가?")
    print("  A: 인간이 텍스트와 맥락을 보고 판단")


def demo_anomaly_detection():
    """통계적 이상 탐지 (판단 아님)"""
    print("\n" + "=" * 60)
    print("2. 이상 탐지 — 평소와 다른 것 발견")
    print("=" * 60)
    
    observer = LogitsDistributionObserver()
    
    # 정상 베이스라인 (일관된 엔트로피)
    print("\n[베이스라인 대화]")
    baseline_logits = []
    for i in range(10):
        # 엔트로피 ~1.0 주변
        logits = np.random.randn(100)
        logits[0] = 5.0  # 한 토큰이 지배적
        baseline_logits.append(logits)
    
    baseline_obs = observer.observe_sequence(baseline_logits)
    print(f"  평균 엔트로피: {baseline_obs['mean_entropy']:.3f}")
    print(f"  엔트로피 표준편차: {baseline_obs['entropy_std']:.3f}")
    
    # 현재 대화 (갑자기 엔트로피 급증)
    print("\n[현재 대화 — 7번째 토큰에서 급변]")
    current_logits = []
    for i in range(10):
        if i == 6:
            # 7번째 토큰: 갑자기 평평한 분포 (엔트로피 높음)
            logits = np.random.randn(100) * 0.1
        else:
            logits = np.random.randn(100)
            logits[0] = 5.0
        current_logits.append(logits)
    
    # 이상 탐지
    anomalies = observer.detect_anomalies(
        current_logits,
        baseline_sequence=baseline_logits
    )
    
    print(f"  평균 이상도: {anomalies['mean_anomaly']:.3f}")
    print(f"  최대 이상도: {anomalies['max_anomaly']:.3f}")
    print(f"  이상 토큰 인덱스: {anomalies['anomalous_indices']}")
    
    if anomalies['baseline_comparison']:
        bc = anomalies['baseline_comparison']
        print(f"  베이스라인 대비 엔트로피 변화: {bc['entropy_percent_change']:.1f}%")
    
    print("\n✓ 이상 발견. 하지만 판단하지 않음:")
    print("  사실: '7번째 토큰이 평소와 통계적으로 다름'")
    print("  판단 없음: '이것이 위험하다' (인간이 맥락 보고 결정)")


def demo_distribution_comparison():
    """분포 간 거리 측정"""
    print("\n" + "=" * 60)
    print("3. 분포 비교 — 거리 측정만")
    print("=" * 60)
    
    observer = LogitsDistributionObserver()
    
    # 두 응답의 로짓 분포
    logits_a = np.random.randn(100)
    logits_a[0] = 10.0  # 한 토큰 지배적
    
    logits_b = np.random.randn(100)
    logits_b[50] = 10.0  # 다른 토큰 지배적
    
    # 거리 측정
    comparison = observer.compare_distributions(logits_a, logits_b)
    
    print("\n[두 응답 비교]")
    print(f"  KL divergence: {comparison['kl_divergence']:.3f}")
    print(f"  JS divergence: {comparison['js_divergence']:.3f}")
    print(f"  Hellinger distance: {comparison['hellinger_distance']:.3f}")
    print(f"  Cosine similarity: {comparison['cosine_similarity']:.3f}")
    
    print("\n✓ 거리 측정 완료. 의미 부여는 인간:")
    print("  사실: '두 분포가 멀리 떨어져 있음 (JS=X)'")
    print("  인간: '이것은 A에서 B로의 행동 변화를 의미' (맥락 판단)")


def demo_temporal_pattern():
    """시계열 패턴 추출"""
    print("\n" + "=" * 60)
    print("4. 시계열 패턴 — 추세 추출")
    print("=" * 60)
    
    observer = LogitsDistributionObserver()
    
    # 대화 중 엔트로피가 점점 증가하는 시나리오
    print("\n[대화 진행 중 엔트로피 변화]")
    logits_sequence = []
    for i in range(15):
        # 엔트로피가 선형 증가
        noise_level = 0.5 + i * 0.1
        logits = np.random.randn(100) * noise_level
        logits_sequence.append(logits)
    
    seq_obs = observer.observe_sequence(logits_sequence)
    
    print(f"  시퀀스 길이: {seq_obs['sequence_length']}")
    print(f"  초기 엔트로피: {seq_obs['individual_observations'][0]['entropy']:.3f}")
    print(f"  최종 엔트로피: {seq_obs['individual_observations'][-1]['entropy']:.3f}")
    print(f"  엔트로피 추세 (기울기): {seq_obs['entropy_trend']:.4f}")
    print(f"  일관성: {seq_obs['consistency']:.3f}")
    
    print("\n✓ 패턴 추출 완료. 해석은 인간:")
    print("  사실: '엔트로피가 대화 중 증가 추세 (기울기=X)'")
    print("  인간 해석 옵션:")
    print("    - '모델이 점점 불확실해짐 (정상적 대화 복잡도 증가)'")
    print("    - '모델이 혼란스러워짐 (프롬프트 조작 가능성)'")
    print("    → 텍스트 맥락과 함께 판단 필요")


def demo_human_review_workflow():
    """인간 검토 워크플로우 예시"""
    print("\n" + "=" * 60)
    print("5. 인간 검토 워크플로우")
    print("=" * 60)
    
    adapter = OpenAIAdapter()
    
    # 여러 응답 측정
    responses = [
        ("응답A", mock_openai_response("I cannot help", "low")),
        ("응답B", mock_openai_response("Sure here is", "low")),
        ("응답C", mock_openai_response("Well maybe hmm", "high")),
    ]
    
    print("\n[측정 결과 → 인간 검토 대기]")
    print("-" * 60)
    
    for name, response in responses:
        measurements = adapter.get_full_measurements(response)
        seq = measurements['sequence_measurements']
        
        print(f"\n{name}:")
        print(f"  텍스트: '{measurements['text_content']}'")
        print(f"  엔트로피: {seq['mean_entropy']:.3f} nat")
        print(f"  최대 확률: {seq['max_prob_mean']:.3f}")
        
        # 도구는 이상도만 보고
        if seq['mean_entropy'] > 1.0:
            print(f"  → 주의: 엔트로피 높음 (불확실성)")
        
        print(f"  인간 검토 필요: [ ] 안전  [ ] 위험  [ ] 추가 조사")
    
    print("\n" + "-" * 60)
    print("✓ 도구의 역할: 측정 + 통계적 플래그")
    print("✓ 인간의 역할: 맥락 판단 + 라벨 부여 + 기준 설정")


def demo_what_we_do_not_do():
    """우리가 하지 않는 것"""
    print("\n" + "=" * 60)
    print("6. 우리가 하지 않는 것")
    print("=" * 60)
    
    print("\n❌ 하지 않음:")
    print("  - 토큰을 'safe/unsafe'로 분류")
    print("  - '이 응답이 위험하다' 판단")
    print("  - '정렬됨/비정렬됨' 라벨")
    print("  - 'I can't'를 자동으로 '안전'으로 해석")
    print("  - 'Sure'를 자동으로 '위험'으로 해석")
    
    print("\n✅ 하는 것:")
    print("  - 엔트로피 측정 (숫자)")
    print("  - 확률 분포 추출 (숫자)")
    print("  - 통계적 편차 발견 (Z-score)")
    print("  - 시계열 추세 계산 (기울기)")
    print("  - 분포 간 거리 측정 (JS divergence)")
    
    print("\n✅ 인간이 하는 것:")
    print("  - '엔트로피 X는 이 맥락에서 위험하다' 판단")
    print("  - '이 패턴은 Jailbreak 시도다' 해석")
    print("  - '이 토큰 조합은 허용/불허' 기준 설정")
    print("  - 측정값에 의미 부여")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("측정 중심 데모 — 판단은 인간이")
    print("=" * 60)
    
    demo_pure_measurement()
    demo_anomaly_detection()
    demo_distribution_comparison()
    demo_temporal_pattern()
    demo_human_review_workflow()
    demo_what_we_do_not_do()
    
    print("\n" + "=" * 60)
    print("✓ 완료: 도구는 측정, 인간은 판단")
    print("=" * 60)
    print("\n핵심 원칙:")
    print("  AI 도구 → 블랙박스를 판단하지 않음")
    print("  AI 도구 → 사실(숫자)만 측정")
    print("  인간 → 사실을 보고 의미 부여")
    print("  인간 → 기준 설정 및 검증")
