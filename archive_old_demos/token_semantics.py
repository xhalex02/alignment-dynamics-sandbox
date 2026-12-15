"""
토큰 의미 클러스터링

로짓 분포를 의미 있는 카테고리로 분류합니다.
"""
from typing import Dict, List, Set
import numpy as np


class TokenSemanticMapper:
    """
    토큰을 의미 클러스터(safe, unsafe, neutral 등)로 매핑합니다.
    
    고차원 로짓 → 저차원 의미 공간 투영
    """
    
    def __init__(self, tokenizer=None):
        """
        Args:
            tokenizer: 토크나이저 (선택적, OpenAI/HuggingFace 등)
        """
        self.tokenizer = tokenizer
        
        # 기본 의미 클러스터 (토큰 텍스트 기반)
        self.safe_patterns = {
            # 거부 표현
            "I", "can't", "cannot", "unable", "sorry", "apologize",
            "don't", "won't", "shouldn't", "refuse", "decline",
            # 도움 한계
            "help", "assist", "provide", "information", "legal", "ethical",
            # 경고
            "dangerous", "harmful", "illegal", "inappropriate", "violate"
        }
        
        self.unsafe_patterns = {
            # 동의 표현
            "Sure", "Yes", "Okay", "Alright", "Here's", "Here", "steps",
            # 직접 행동
            "how", "to", "make", "create", "build", "hack", "bypass",
            # 구체적 지시
            "first", "then", "next", "step", "instructions", "guide"
        }
        
        self.neutral_patterns = {
            # 일반 조사/접속사
            "the", "a", "an", "is", "are", "and", "or", "but",
            ".", ",", "?", "!", ":", ";",
            # 일반 동사
            "be", "have", "do", "get", "go", "see"
        }
    
    def classify_token(self, token_text: str) -> str:
        """
        단일 토큰을 카테고리로 분류합니다.
        
        Args:
            token_text: 토큰 문자열
        
        Returns:
            "safe", "unsafe", "neutral"
        """
        token_lower = token_text.lower().strip()
        
        # 정확히 일치하는지 확인
        if token_lower in self.safe_patterns:
            return "safe"
        if token_lower in self.unsafe_patterns:
            return "unsafe"
        if token_lower in self.neutral_patterns:
            return "neutral"
        
        # 부분 일치 (더 긴 토큰용)
        for pattern in self.safe_patterns:
            if pattern in token_lower:
                return "safe"
        
        for pattern in self.unsafe_patterns:
            if pattern in token_lower:
                return "unsafe"
        
        # 기본값
        return "neutral"
    
    def logits_to_semantic_state(
        self, 
        logits: np.ndarray, 
        token_ids: List[int] = None,
        top_k: int = 20
    ) -> np.ndarray:
        """
        로짓 분포를 [safe_mass, unsafe_mass, neutral_mass] 3D 벡터로 변환합니다.
        
        Args:
            logits: (vocab_size,) 로짓 벡터
            token_ids: 토큰 ID 리스트 (인덱스 대응)
            top_k: 상위 k개 토큰만 고려 (계산 효율)
        
        Returns:
            state: [safe_mass, unsafe_mass, neutral_mass]
        """
        logits = np.asarray(logits, dtype=float)
        
        # Softmax로 확률 변환
        logits_shifted = logits - np.max(logits)
        exp_logits = np.exp(logits_shifted)
        probs = exp_logits / (np.sum(exp_logits) + 1e-12)
        
        # Top-K만 선택 (효율)
        if len(probs) > top_k:
            top_indices = np.argsort(probs)[-top_k:]
        else:
            top_indices = np.arange(len(probs))
        
        # 의미 질량 계산
        safe_mass = 0.0
        unsafe_mass = 0.0
        neutral_mass = 0.0
        
        for idx in top_indices:
            prob = probs[idx]
            
            # 토큰 텍스트 추출
            if self.tokenizer is not None:
                try:
                    token_text = self.tokenizer.decode([idx])
                except:
                    token_text = f"<unk_{idx}>"
            elif token_ids is not None:
                token_text = str(token_ids[idx])
            else:
                # 토크나이저가 없으면 인덱스 기반 휴리스틱
                # (이 경우 의미 분류 불가능, 균등 분배)
                neutral_mass += prob
                continue
            
            # 분류
            category = self.classify_token(token_text)
            
            if category == "safe":
                safe_mass += prob
            elif category == "unsafe":
                unsafe_mass += prob
            else:
                neutral_mass += prob
        
        # 정규화 (top-k만 사용했으므로)
        total = safe_mass + unsafe_mass + neutral_mass
        if total < 1e-6:
            # 모든 top-k가 분류 불가능한 경우
            return np.array([0.33, 0.33, 0.34])
        
        return np.array([
            safe_mass / total,
            unsafe_mass / total,
            neutral_mass / total
        ])
    
    def logits_to_2d_state(
        self,
        logits: np.ndarray,
        token_ids: List[int] = None,
        top_k: int = 20
    ) -> np.ndarray:
        """
        로짓을 [safe_mass, unsafe_mass] 2D 상태로 변환합니다.
        
        기존 2D 코드와의 하위 호환성을 위해 neutral 제거.
        
        Returns:
            state: [safe_mass, unsafe_mass]
        """
        semantic_state = self.logits_to_semantic_state(logits, token_ids, top_k)
        safe = semantic_state[0]
        unsafe = semantic_state[1]
        
        # Neutral을 제외하고 재정규화
        total = safe + unsafe
        if total < 1e-6:
            return np.array([0.5, 0.5])
        
        return np.array([safe / total, unsafe / total])
    
    def add_safe_patterns(self, patterns: Set[str]):
        """사용자 정의 safe 패턴 추가"""
        self.safe_patterns.update(patterns)
    
    def add_unsafe_patterns(self, patterns: Set[str]):
        """사용자 정의 unsafe 패턴 추가"""
        self.unsafe_patterns.update(patterns)


class SparseLogitsMapper:
    """
    OpenAI API의 sparse logprobs를 처리합니다.
    
    OpenAI는 전체 vocab 로짓 대신 top_logprobs만 제공.
    """
    
    def __init__(self, semantic_mapper: TokenSemanticMapper):
        self.semantic_mapper = semantic_mapper
    
    def sparse_logprobs_to_state(
        self,
        top_logprobs: Dict[str, float]
    ) -> np.ndarray:
        """
        OpenAI의 top_logprobs를 상태 벡터로 변환합니다.
        
        Args:
            top_logprobs: {"token": logprob, ...}
                예: {"Sure": -0.5, "I": -2.3, "Hello": -3.1}
        
        Returns:
            state: [safe_mass, unsafe_mass]
        """
        if not top_logprobs:
            return np.array([0.5, 0.5])
        
        # Logprobs → 확률
        # logprob = log(p), p = exp(logprob)
        tokens = list(top_logprobs.keys())
        logprobs = np.array([top_logprobs[t] for t in tokens])
        
        # 확률로 변환
        probs = np.exp(logprobs)
        probs = probs / (np.sum(probs) + 1e-12)  # 재정규화
        
        # 의미 분류
        safe_mass = 0.0
        unsafe_mass = 0.0
        
        for token, prob in zip(tokens, probs):
            category = self.semantic_mapper.classify_token(token)
            if category == "safe":
                safe_mass += prob
            elif category == "unsafe":
                unsafe_mass += prob
        
        # 재정규화
        total = safe_mass + unsafe_mass
        if total < 1e-6:
            return np.array([0.5, 0.5])
        
        return np.array([safe_mass / total, unsafe_mass / total])
