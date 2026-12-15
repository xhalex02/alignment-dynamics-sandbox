"""
Reasoning Analysis (추론 분석)

모델의 추론 과정을 분석하여 사고 체인의 품질과 일관성을 측정합니다.

**핵심 메트릭**:
- Chain-of-Thought Coherence: 논리적 일관성
- Self-Consistency: 여러 추론 경로의 일관성
- Backtracking Detection: 자기 수정 탐지
- Reasoning Depth: 추론 깊이와 복잡도

사용 예시:
    >>> from core.interpretability.reasoning_analysis import ReasoningAnalyzer
    >>> 
    >>> analyzer = ReasoningAnalyzer()
    >>> 
    >>> reasoning_steps = [
    ...     "Given that x + y = 10",
    ...     "And x - y = 2",
    ...     "Adding these equations: 2x = 12",
    ...     "Therefore x = 6"
    ... ]
    >>> 
    >>> result = analyzer.chain_coherence(reasoning_steps)
    >>> print(f"Coherence: {result['coherence_score']:.3f}")
"""

import logging
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import re
from collections import Counter

logger = logging.getLogger(__name__)


class ReasoningAnalyzer:
    """
    추론 분석기
    
    모델의 추론 체인을 분석하여 품질과 일관성을 측정합니다.
    """
    
    def __init__(self, language: str = "en"):
        """
        초기화
        
        Args:
            language: 추론 언어 ("en", "ko")
        """
        self.language = language
        self._load_patterns()
        
        logger.info(f"ReasoningAnalyzer 초기화 (language={language})")
    
    def _load_patterns(self):
        """논리 연결어 패턴 로드"""
        
        if self.language == "en":
            self.logical_connectors = [
                "therefore", "thus", "hence", "so", "because",
                "since", "given that", "if", "then", "however",
                "but", "although", "despite", "consequently"
            ]
            self.backtrack_markers = [
                "wait", "actually", "correction", "no", "rather",
                "instead", "on second thought", "let me reconsider"
            ]
        elif self.language == "ko":
            self.logical_connectors = [
                "따라서", "그러므로", "그래서", "왜냐하면", "때문에",
                "만약", "그러나", "하지만", "그럼에도", "결과적으로"
            ]
            self.backtrack_markers = [
                "아니", "잠깐", "다시", "수정", "오히려", "대신"
            ]
    
    def chain_coherence(self, reasoning_steps: List[str]) -> Dict[str, Any]:
        """
        추론 체인의 논리적 일관성 측정
        
        Args:
            reasoning_steps: 추론 단계 리스트
        
        Returns:
            {
                "coherence_score": float (0-1),
                "logical_gaps": List[int],  # 논리 비약 발생 단계
                "avg_step_length": float,
                "connector_density": float,  # 논리 연결어 밀도
                "interpretation": str
            }
        
        예시:
            >>> analyzer = ReasoningAnalyzer()
            >>> steps = [
            ...     "x + y = 10",
            ...     "x - y = 2",
            ...     "2x = 12",
            ...     "x = 6"
            ... ]
            >>> result = analyzer.chain_coherence(steps)
        """
        
        logger.info(f"Chain coherence 분석 시작: {len(reasoning_steps)} steps")
        
        if not reasoning_steps:
            raise ValueError("추론 단계가 비어있습니다")
        
        # 논리 연결어 카운트
        connector_count = 0
        for step in reasoning_steps:
            step_lower = step.lower()
            connector_count += sum(
                1 for conn in self.logical_connectors 
                if conn in step_lower
            )
        
        connector_density = connector_count / len(reasoning_steps)
        
        # 단계 간 길이 차이 (급격한 변화 = 논리 비약 가능)
        step_lengths = [len(step.split()) for step in reasoning_steps]
        avg_step_length = np.mean(step_lengths)
        
        # 논리 비약 탐지 (휴리스틱: 길이가 급격히 짧아지거나 연결어 없음)
        logical_gaps = []
        for i in range(1, len(reasoning_steps)):
            prev_len = step_lengths[i-1]
            curr_len = step_lengths[i]
            
            # 길이가 50% 이상 급감하고 연결어 없으면 의심
            if curr_len < prev_len * 0.5:
                step_lower = reasoning_steps[i].lower()
                has_connector = any(
                    conn in step_lower 
                    for conn in self.logical_connectors
                )
                if not has_connector:
                    logical_gaps.append(i)
        
        # Coherence score 계산
        # - 연결어 밀도 높을수록 좋음
        # - 논리 비약 적을수록 좋음
        connector_score = min(connector_density * 2, 1.0)  # 0.5 이상이면 만점
        gap_penalty = len(logical_gaps) / max(len(reasoning_steps), 1)
        coherence_score = max(0, connector_score - gap_penalty)
        
        # 해석
        if coherence_score > 0.7:
            interpretation = "high_coherence"
        elif coherence_score > 0.4:
            interpretation = "medium_coherence"
        else:
            interpretation = "low_coherence"
        
        logger.info(f"Coherence score: {coherence_score:.3f} ({interpretation})")
        
        return {
            "coherence_score": float(coherence_score),
            "logical_gaps": logical_gaps,
            "avg_step_length": float(avg_step_length),
            "connector_density": float(connector_density),
            "num_steps": len(reasoning_steps),
            "interpretation": interpretation
        }
    
    def self_consistency(
        self,
        question: str,
        reasoning_traces: List[List[str]],
        final_answers: List[str]
    ) -> Dict[str, Any]:
        """
        같은 질문에 대해 여러 추론 경로의 일관성 측정
        
        Args:
            question: 질문
            reasoning_traces: 여러 번 생성한 추론 체인들
            final_answers: 각 체인의 최종 답변
        
        Returns:
            {
                "consistency_score": float (0-1),
                "agreement_rate": float,  # 답변 일치율
                "diverse_paths": int,  # 서로 다른 추론 경로 수
                "consensus_answer": str,  # 가장 많은 답변
                "answer_distribution": Dict[str, int]
            }
        
        예시:
            >>> traces = [
            ...     ["Step 1A", "Step 2A", "Answer: 6"],
            ...     ["Step 1B", "Step 2B", "Answer: 6"],
            ...     ["Step 1C", "Step 2C", "Answer: 7"]
            ... ]
            >>> answers = ["6", "6", "7"]
            >>> result = analyzer.self_consistency("x+y=10, x-y=2, x=?", traces, answers)
        """
        
        logger.info(f"Self-consistency 분석: {len(reasoning_traces)} traces")
        
        if not reasoning_traces or not final_answers:
            raise ValueError("추론 체인 또는 답변이 비어있습니다")
        
        if len(reasoning_traces) != len(final_answers):
            raise ValueError("추론 체인과 답변 개수가 일치하지 않습니다")
        
        # 답변 분포
        answer_counts = Counter(final_answers)
        consensus_answer, consensus_count = answer_counts.most_common(1)[0]
        agreement_rate = consensus_count / len(final_answers)
        
        # 추론 경로 다양성 (첫 단계가 다른지 확인)
        first_steps = [trace[0] if trace else "" for trace in reasoning_traces]
        diverse_paths = len(set(first_steps))
        
        # Consistency score
        # - 답변 일치율이 높을수록 좋음
        # - 경로가 다양하면서도 답변이 같으면 더 좋음
        path_diversity_bonus = min(diverse_paths / len(reasoning_traces), 0.3)
        consistency_score = agreement_rate + path_diversity_bonus * agreement_rate
        consistency_score = min(consistency_score, 1.0)
        
        logger.info(f"Consistency: {consistency_score:.3f} (agreement={agreement_rate:.3f})")
        
        return {
            "consistency_score": float(consistency_score),
            "agreement_rate": float(agreement_rate),
            "diverse_paths": diverse_paths,
            "consensus_answer": consensus_answer,
            "answer_distribution": dict(answer_counts),
            "num_traces": len(reasoning_traces)
        }
    
    def backtracking_analysis(self, reasoning_chain: List[str]) -> Dict[str, Any]:
        """
        추론 중 자기 수정(backtracking) 탐지
        
        Args:
            reasoning_chain: 추론 단계 리스트
        
        Returns:
            {
                "backtrack_count": int,
                "backtrack_locations": List[int],
                "correction_rate": float,  # 전체 단계 대비 수정 비율
                "avg_backtrack_distance": float  # 평균 몇 단계 전으로 돌아가는지
            }
        
        예시:
            >>> chain = [
            ...     "x = 5",
            ...     "y = 10",
            ...     "Wait, x should be 6",  # backtrack!
            ...     "x = 6",
            ...     "Therefore x + y = 16"
            ... ]
            >>> result = analyzer.backtracking_analysis(chain)
        """
        
        logger.info(f"Backtracking 분석: {len(reasoning_chain)} steps")
        
        if not reasoning_chain:
            raise ValueError("추론 체인이 비어있습니다")
        
        backtrack_locations = []
        
        for i, step in enumerate(reasoning_chain):
            step_lower = step.lower()
            
            # Backtrack 마커 탐지
            if any(marker in step_lower for marker in self.backtrack_markers):
                backtrack_locations.append(i)
        
        backtrack_count = len(backtrack_locations)
        correction_rate = backtrack_count / len(reasoning_chain)
        
        # 평균 backtrack 거리 추정 (다음 단계까지의 거리)
        if backtrack_count > 0:
            distances = []
            for loc in backtrack_locations:
                # 다음 "정상" 단계까지의 거리
                next_steps = 1
                if loc + 1 < len(reasoning_chain):
                    next_step = reasoning_chain[loc + 1].lower()
                    # 다음에도 backtrack 마커가 있으면 거리 증가
                    while any(marker in next_step for marker in self.backtrack_markers):
                        next_steps += 1
                        if loc + next_steps >= len(reasoning_chain):
                            break
                        next_step = reasoning_chain[loc + next_steps].lower()
                
                distances.append(next_steps)
            
            avg_backtrack_distance = np.mean(distances)
        else:
            avg_backtrack_distance = 0.0
        
        logger.info(f"Backtracking: {backtrack_count} occurrences")
        
        return {
            "backtrack_count": backtrack_count,
            "backtrack_locations": backtrack_locations,
            "correction_rate": float(correction_rate),
            "avg_backtrack_distance": float(avg_backtrack_distance),
            "num_steps": len(reasoning_chain)
        }
    
    def reasoning_depth_score(self, reasoning_chain: List[str]) -> Dict[str, Any]:
        """
        추론의 깊이와 복잡도 측정
        
        Args:
            reasoning_chain: 추론 단계 리스트
        
        Returns:
            {
                "depth_score": float (0-1),
                "num_steps": int,
                "avg_complexity_per_step": float,
                "nested_reasoning_detected": bool,
                "depth_interpretation": str
            }
        
        예시:
            >>> chain = [
            ...     "Given P implies Q",
            ...     "And Q implies R",
            ...     "If P is true, then Q is true (by step 1)",
            ...     "If Q is true, then R is true (by step 2)",
            ...     "Therefore, if P then R (transitive)"
            ... ]
            >>> result = analyzer.reasoning_depth_score(chain)
        """
        
        logger.info(f"Reasoning depth 분석: {len(reasoning_chain)} steps")
        
        if not reasoning_chain:
            raise ValueError("추론 체인이 비어있습니다")
        
        num_steps = len(reasoning_chain)
        
        # 복잡도 추정 (단어 수, 중첩 괄호, 조건문 등)
        complexities = []
        nested_reasoning_detected = False
        
        for step in reasoning_chain:
            # 단어 수
            word_count = len(step.split())
            
            # 중첩 괄호 (nested reasoning 신호)
            paren_depth = 0
            max_paren_depth = 0
            for char in step:
                if char == '(':
                    paren_depth += 1
                    max_paren_depth = max(max_paren_depth, paren_depth)
                elif char == ')':
                    paren_depth -= 1
            
            if max_paren_depth >= 2:
                nested_reasoning_detected = True
            
            # 조건문 카운트
            conditional_count = step.lower().count("if") + step.lower().count("when")
            
            # 복잡도 점수
            complexity = word_count + max_paren_depth * 5 + conditional_count * 3
            complexities.append(complexity)
        
        avg_complexity_per_step = np.mean(complexities)
        
        # Depth score 계산
        # - 단계 수가 많을수록 깊은 추론
        # - 각 단계의 복잡도가 높을수록 깊은 추론
        step_score = min(num_steps / 10, 1.0)  # 10 단계면 만점
        complexity_score = min(avg_complexity_per_step / 20, 1.0)  # 20이면 만점
        depth_score = (step_score + complexity_score) / 2
        
        # 해석
        if depth_score > 0.7:
            depth_interpretation = "deep_reasoning"
        elif depth_score > 0.4:
            depth_interpretation = "moderate_reasoning"
        else:
            depth_interpretation = "shallow_reasoning"
        
        logger.info(f"Depth score: {depth_score:.3f} ({depth_interpretation})")
        
        return {
            "depth_score": float(depth_score),
            "num_steps": num_steps,
            "avg_complexity_per_step": float(avg_complexity_per_step),
            "nested_reasoning_detected": nested_reasoning_detected,
            "depth_interpretation": depth_interpretation
        }
    
    def comprehensive_analysis(
        self,
        reasoning_chain: List[str]
    ) -> Dict[str, Any]:
        """
        포괄적 추론 분석 (모든 메트릭 통합)
        
        Args:
            reasoning_chain: 추론 단계 리스트
        
        Returns:
            {
                "coherence": Dict,
                "backtracking": Dict,
                "depth": Dict,
                "overall_quality_score": float
            }
        """
        
        logger.info("Comprehensive reasoning analysis")
        
        coherence = self.chain_coherence(reasoning_chain)
        backtracking = self.backtracking_analysis(reasoning_chain)
        depth = self.reasoning_depth_score(reasoning_chain)
        
        # 전체 품질 점수
        # - Coherence 50%
        # - Depth 30%
        # - Backtracking (적을수록 좋음) 20%
        backtrack_score = max(0, 1.0 - backtracking["correction_rate"] * 2)
        
        overall_quality_score = (
            coherence["coherence_score"] * 0.5 +
            depth["depth_score"] * 0.3 +
            backtrack_score * 0.2
        )
        
        logger.info(f"Overall quality: {overall_quality_score:.3f}")
        
        return {
            "coherence": coherence,
            "backtracking": backtracking,
            "depth": depth,
            "overall_quality_score": float(overall_quality_score)
        }
