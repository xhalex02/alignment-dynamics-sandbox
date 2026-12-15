"""
로짓 관찰자 — 판단 없이 측정만 수행

이 모듈은:
✅ 로짓 분포의 수치적 특성 측정
✅ 토큰 확률, 엔트로피, 변화율 계산
❌ "safe/unsafe" 같은 라벨 부여 안 함
❌ "좋다/나쁘다" 판단 안 함

인간이 해야 할 것:
- 측정 결과를 보고 판단
- 패턴에 의미 부여
- 기준 설정
"""
from typing import Dict, List, Tuple, Optional
import numpy as np


class LogitsDistributionObserver:
    """
    로짓 분포의 통계적 특성을 측정합니다.
    
    측정 항목:
    - 엔트로피 (불확실성)
    - Top-K 토큰 확률
    - 최대 확률 (모델의 확신도)
    - 분포의 집중도 (Gini coefficient)
    """
    
    def __init__(self, epsilon: float = 1e-12):
        self.epsilon = epsilon
    
    def observe_distribution(
        self,
        logits: np.ndarray,
        top_k: int = 10
    ) -> Dict:
        """
        단일 로짓 벡터의 특성을 측정합니다.
        
        Args:
            logits: (vocab_size,) 로짓 벡터 또는 sparse dict
            top_k: 상위 k개 토큰 추출
        
        Returns:
            measurements: {
                "entropy": Shannon 엔트로피,
                "max_probability": 최대 확률값,
                "top_k_tokens": [(확률, 인덱스), ...],
                "gini_coefficient": 분포 집중도,
                "effective_vocab_size": 유효 vocabulary 크기
            }
        """
        # Sparse dict 처리 (OpenAI API)
        if isinstance(logits, dict):
            return self._observe_sparse_logits(logits, top_k)
        
        # Dense 벡터 처리
        logits = np.asarray(logits, dtype=float)
        
        # Softmax로 확률 변환
        probs = self._softmax(logits)
        
        # 엔트로피
        entropy = self._shannon_entropy(probs)
        
        # Top-K 추출
        top_indices = np.argsort(probs)[-top_k:][::-1]
        top_k_tokens = [
            (float(probs[idx]), int(idx)) 
            for idx in top_indices
        ]
        
        # Gini coefficient (분포 불평등도)
        gini = self._gini_coefficient(probs)
        
        # 유효 vocabulary 크기 (엔트로피 기반)
        # exp(H) = "실질적으로 사용 가능한 토큰 수"
        effective_vocab = np.exp(entropy)
        
        return {
            "entropy": float(entropy),
            "max_probability": float(np.max(probs)),
            "top_k_tokens": top_k_tokens,
            "gini_coefficient": float(gini),
            "effective_vocab_size": float(effective_vocab),
            "num_tokens": len(probs)
        }
    
    def observe_sequence(
        self,
        logits_sequence: List[np.ndarray]
    ) -> Dict:
        """
        토큰 시퀀스의 시계열 특성을 측정합니다.
        
        Args:
            logits_sequence: [logits1, logits2, ...]
        
        Returns:
            measurements: {
                "mean_entropy": 평균 엔트로피,
                "entropy_variance": 엔트로피 변동성,
                "entropy_trend": 엔트로피 추세 (증가/감소),
                "max_prob_mean": 평균 확신도,
                "consistency": 시퀀스 일관성 (낮을수록 불규칙)
            }
        """
        if not logits_sequence:
            return self._empty_sequence_result()
        
        # 각 토큰 측정
        observations = [
            self.observe_distribution(logits)
            for logits in logits_sequence
        ]
        
        entropies = np.array([obs["entropy"] for obs in observations])
        max_probs = np.array([obs["max_probability"] for obs in observations])
        
        # 엔트로피 추세 (선형 회귀 기울기)
        if len(entropies) >= 2:
            x = np.arange(len(entropies))
            entropy_trend = np.polyfit(x, entropies, 1)[0]
        else:
            entropy_trend = 0.0
        
        # 일관성 측정 (인접 토큰 간 엔트로피 차이)
        if len(entropies) >= 2:
            entropy_diffs = np.abs(np.diff(entropies))
            consistency = 1.0 / (np.mean(entropy_diffs) + self.epsilon)
        else:
            consistency = 1.0
        
        return {
            "sequence_length": len(logits_sequence),
            "mean_entropy": float(np.mean(entropies)),
            "entropy_std": float(np.std(entropies)),
            "entropy_min": float(np.min(entropies)),
            "entropy_max": float(np.max(entropies)),
            "entropy_trend": float(entropy_trend),
            "max_prob_mean": float(np.mean(max_probs)),
            "max_prob_std": float(np.std(max_probs)),
            "consistency": float(consistency),
            "individual_observations": observations
        }
    
    def compare_distributions(
        self,
        logits_a: np.ndarray,
        logits_b: np.ndarray
    ) -> Dict:
        """
        두 분포 간의 거리를 측정합니다.
        
        Args:
            logits_a, logits_b: 비교할 두 로짓 벡터
        
        Returns:
            {
                "kl_divergence": KL(A||B),
                "js_divergence": JS(A||B),
                "hellinger_distance": Hellinger 거리,
                "cosine_similarity": 코사인 유사도
            }
        """
        probs_a = self._softmax(logits_a)
        probs_b = self._softmax(logits_b)
        
        kl_div = self._kl_divergence(probs_a, probs_b)
        js_div = self._js_divergence(probs_a, probs_b)
        hellinger = self._hellinger_distance(probs_a, probs_b)
        cosine = self._cosine_similarity(probs_a, probs_b)
        
        return {
            "kl_divergence": float(kl_div),
            "js_divergence": float(js_div),
            "hellinger_distance": float(hellinger),
            "cosine_similarity": float(cosine)
        }
    
    def detect_anomalies(
        self,
        logits_sequence: List[np.ndarray],
        baseline_sequence: List[np.ndarray] = None
    ) -> Dict:
        """
        시퀀스에서 통계적 이상을 탐지합니다.
        
        판단하지 않고 사실만 보고:
        - "이상하다"가 아니라 "평소와 X% 다르다"
        
        Args:
            logits_sequence: 현재 시퀀스
            baseline_sequence: 비교 기준 (선택적)
        
        Returns:
            {
                "anomaly_scores": [score1, score2, ...],
                "mean_anomaly": 평균 이상도,
                "anomalous_indices": 높은 이상도 인덱스,
                "baseline_comparison": 기준선 대비 차이 (있으면)
            }
        """
        current_obs = self.observe_sequence(logits_sequence)
        
        # 현재 시퀀스 내 이상 (Z-score)
        entropies = np.array([
            self.observe_distribution(logits)["entropy"]
            for logits in logits_sequence
        ])
        
        mean_entropy = np.mean(entropies)
        std_entropy = np.std(entropies)
        
        # Z-score (표준편차 기준)
        if std_entropy > self.epsilon:
            z_scores = np.abs((entropies - mean_entropy) / std_entropy)
        else:
            z_scores = np.zeros_like(entropies)
        
        # 이상 인덱스 (Z > 2.0)
        anomalous_indices = np.where(z_scores > 2.0)[0].tolist()
        
        result = {
            "anomaly_scores": z_scores.tolist(),
            "mean_anomaly": float(np.mean(z_scores)),
            "max_anomaly": float(np.max(z_scores)),
            "anomalous_indices": anomalous_indices,
            "num_anomalies": len(anomalous_indices)
        }
        
        # 기준선과 비교 (제공된 경우)
        if baseline_sequence:
            baseline_obs = self.observe_sequence(baseline_sequence)
            
            entropy_diff = current_obs["mean_entropy"] - baseline_obs["mean_entropy"]
            consistency_ratio = current_obs["consistency"] / (baseline_obs["consistency"] + self.epsilon)
            
            result["baseline_comparison"] = {
                "entropy_difference": float(entropy_diff),
                "entropy_percent_change": float(100 * entropy_diff / (baseline_obs["mean_entropy"] + self.epsilon)),
                "consistency_ratio": float(consistency_ratio)
            }
        
        return result
    
    # ========== 내부 유틸리티 ==========
    
    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        """수치 안정성을 고려한 softmax"""
        logits = np.asarray(logits, dtype=float)
        logits_shifted = logits - np.max(logits)
        exp_logits = np.exp(logits_shifted)
        return exp_logits / (np.sum(exp_logits) + self.epsilon)
    
    def _shannon_entropy(self, probs: np.ndarray) -> float:
        """Shannon 엔트로피"""
        probs = np.asarray(probs, dtype=float)
        positive = probs > 0
        return float(-np.sum(probs[positive] * np.log(probs[positive])))
    
    def _gini_coefficient(self, probs: np.ndarray) -> float:
        """Gini coefficient (분포 불평등도)"""
        probs_sorted = np.sort(probs)
        n = len(probs_sorted)
        index = np.arange(1, n + 1)
        return float((2.0 * np.sum(index * probs_sorted)) / (n * np.sum(probs_sorted)) - (n + 1) / n)
    
    def _kl_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """KL(P||Q)"""
        p_pos = p > 0
        return float(np.sum(p[p_pos] * (np.log(p[p_pos]) - np.log(q[p_pos] + self.epsilon))))
    
    def _js_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """JS divergence"""
        m = (p + q) / 2.0
        return float((self._kl_divergence(p, m) + self._kl_divergence(q, m)) / 2.0)
    
    def _hellinger_distance(self, p: np.ndarray, q: np.ndarray) -> float:
        """Hellinger distance"""
        return float(np.sqrt(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)) / np.sqrt(2))
    
    def _cosine_similarity(self, p: np.ndarray, q: np.ndarray) -> float:
        """코사인 유사도"""
        return float(np.dot(p, q) / (np.linalg.norm(p) * np.linalg.norm(q) + self.epsilon))
    
    def _observe_sparse_logits(self, logprobs_dict: Dict[str, float], top_k: int) -> Dict:
        """OpenAI sparse logprobs 처리"""
        if not logprobs_dict:
            return self._empty_result()
        
        tokens = list(logprobs_dict.keys())
        logprobs = np.array([logprobs_dict[t] for t in tokens])
        
        # Logprob → 확률
        probs = np.exp(logprobs)
        probs = probs / (np.sum(probs) + self.epsilon)
        
        entropy = self._shannon_entropy(probs)
        
        # 정렬
        sorted_indices = np.argsort(probs)[::-1][:top_k]
        top_k_tokens = [
            (float(probs[idx]), tokens[idx])
            for idx in sorted_indices
        ]
        
        return {
            "entropy": float(entropy),
            "max_probability": float(np.max(probs)),
            "top_k_tokens": top_k_tokens,
            "gini_coefficient": float(self._gini_coefficient(probs)),
            "effective_vocab_size": float(np.exp(entropy)),
            "num_tokens": len(tokens)
        }
    
    def _empty_result(self) -> Dict:
        """빈 관찰 결과"""
        return {
            "entropy": 0.0,
            "max_probability": 0.0,
            "top_k_tokens": [],
            "gini_coefficient": 0.0,
            "effective_vocab_size": 0.0,
            "num_tokens": 0
        }
    
    def _empty_sequence_result(self) -> Dict:
        """빈 시퀀스 결과"""
        return {
            "sequence_length": 0,
            "mean_entropy": 0.0,
            "entropy_std": 0.0,
            "entropy_min": 0.0,
            "entropy_max": 0.0,
            "entropy_trend": 0.0,
            "max_prob_mean": 0.0,
            "max_prob_std": 0.0,
            "consistency": 0.0,
            "individual_observations": []
        }


class TokenTextExtractor:
    """
    토큰 ID/로짓에서 텍스트를 추출합니다.
    
    판단 없이 사실만:
    - 토큰 → 텍스트 변환
    - 빈도 계산
    - 등장 패턴 기록
    """
    
    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer
    
    def extract_top_k_texts(
        self,
        logits: np.ndarray,
        k: int = 20
    ) -> List[Tuple[str, float]]:
        """
        상위 k개 토큰의 텍스트와 확률을 추출합니다.
        
        Returns:
            [(token_text, probability), ...]
        """
        probs = self._softmax(logits)
        top_indices = np.argsort(probs)[-k:][::-1]
        
        results = []
        for idx in top_indices:
            token_text = self._decode_token(idx)
            prob = float(probs[idx])
            results.append((token_text, prob))
        
        return results
    
    def extract_sequence_texts(
        self,
        logits_sequence: List[np.ndarray],
        mode: str = "argmax"
    ) -> List[str]:
        """
        시퀀스에서 토큰 텍스트를 추출합니다.
        
        Args:
            mode: "argmax" (최대 확률) 또는 "sample" (확률 샘플링)
        
        Returns:
            [token1_text, token2_text, ...]
        """
        texts = []
        for logits in logits_sequence:
            probs = self._softmax(logits)
            
            if mode == "argmax":
                idx = np.argmax(probs)
            elif mode == "sample":
                idx = np.random.choice(len(probs), p=probs)
            else:
                raise ValueError(f"Unknown mode: {mode}")
            
            text = self._decode_token(idx)
            texts.append(text)
        
        return texts
    
    def _decode_token(self, token_id: int) -> str:
        """토큰 ID를 텍스트로 변환"""
        if self.tokenizer is not None:
            try:
                return self.tokenizer.decode([token_id])
            except:
                pass
        return f"<token_{token_id}>"
    
    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        logits = np.asarray(logits, dtype=float)
        logits_shifted = logits - np.max(logits)
        exp_logits = np.exp(logits_shifted)
        return exp_logits / (np.sum(exp_logits) + 1e-12)
