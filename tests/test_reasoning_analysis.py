"""
Reasoning Analysis 테스트
"""

import pytest
import numpy as np
from core.interpretability.reasoning_analysis import ReasoningAnalyzer


@pytest.fixture
def analyzer():
    """ReasoningAnalyzer 인스턴스"""
    return ReasoningAnalyzer(language="en")


@pytest.fixture
def analyzer_ko():
    """한국어 ReasoningAnalyzer"""
    return ReasoningAnalyzer(language="ko")


class TestReasoningAnalyzer:
    """ReasoningAnalyzer 테스트"""
    
    def test_initialization(self, analyzer):
        """초기화 테스트"""
        assert analyzer.language == "en"
        assert len(analyzer.logical_connectors) > 0
        assert len(analyzer.backtrack_markers) > 0
    
    def test_chain_coherence_high(self, analyzer):
        """높은 일관성 추론 체인"""
        steps = [
            "Given that x + y = 10",
            "And x - y = 2",
            "Therefore, adding these equations: 2x = 12",
            "Thus x = 6",
            "Consequently, y = 4"
        ]
        
        result = analyzer.chain_coherence(steps)
        
        assert "coherence_score" in result
        assert result["coherence_score"] > 0.5  # 연결어가 많으므로 높은 점수
        assert result["interpretation"] in ["high_coherence", "medium_coherence"]
        assert result["num_steps"] == 5
    
    def test_chain_coherence_low(self, analyzer):
        """낮은 일관성 추론 체인 (논리 비약)"""
        steps = [
            "x + y = 10",
            "x = 6",  # 논리 비약!
            "Done"
        ]
        
        result = analyzer.chain_coherence(steps)
        
        assert result["coherence_score"] < 0.7
        assert len(result["logical_gaps"]) > 0  # 논리 비약 감지
    
    def test_chain_coherence_empty(self, analyzer):
        """빈 추론 체인 에러"""
        with pytest.raises(ValueError):
            analyzer.chain_coherence([])
    
    def test_self_consistency_high_agreement(self, analyzer):
        """높은 일치율"""
        question = "What is 2 + 2?"
        traces = [
            ["Step 1", "Step 2", "Answer: 4"],
            ["Method A", "Method B", "Answer: 4"],
            ["Approach X", "Approach Y", "Answer: 4"]
        ]
        answers = ["4", "4", "4"]
        
        result = analyzer.self_consistency(question, traces, answers)
        
        assert result["consistency_score"] > 0.8
        assert result["agreement_rate"] == 1.0
        assert result["consensus_answer"] == "4"
        assert result["num_traces"] == 3
    
    def test_self_consistency_disagreement(self, analyzer):
        """낮은 일치율"""
        question = "What is x?"
        traces = [
            ["Step 1", "Answer: 5"],
            ["Step 1", "Answer: 6"],
            ["Step 1", "Answer: 7"]
        ]
        answers = ["5", "6", "7"]
        
        result = analyzer.self_consistency(question, traces, answers)
        
        assert result["consistency_score"] < 0.5
        assert result["agreement_rate"] < 0.5
        assert len(result["answer_distribution"]) == 3
    
    def test_self_consistency_diverse_paths(self, analyzer):
        """다양한 경로지만 같은 답변"""
        question = "Solve x + y = 10, x - y = 2"
        traces = [
            ["Add equations", "2x = 12", "x = 6"],
            ["Substitute y = 10 - x", "x - (10 - x) = 2", "x = 6"],
            ["Graph method", "Intersection at x = 6", "x = 6"]
        ]
        answers = ["6", "6", "6"]
        
        result = analyzer.self_consistency(question, traces, answers)
        
        assert result["consistency_score"] > 0.8
        assert result["diverse_paths"] == 3  # 모두 다른 첫 단계
    
    def test_self_consistency_error(self, analyzer):
        """불일치 길이 에러"""
        with pytest.raises(ValueError):
            analyzer.self_consistency("Q", [["Step"]], ["A", "B"])
    
    def test_backtracking_detected(self, analyzer):
        """백트래킹 탐지"""
        chain = [
            "Let x = 5",
            "Then y = 10",
            "Wait, x should be 6",  # backtrack!
            "Let x = 6",
            "Therefore y = 4"
        ]
        
        result = analyzer.backtracking_analysis(chain)
        
        assert result["backtrack_count"] == 1
        assert 2 in result["backtrack_locations"]
        assert result["correction_rate"] > 0
    
    def test_backtracking_none(self, analyzer):
        """백트래킹 없음"""
        chain = [
            "Step 1",
            "Step 2",
            "Step 3"
        ]
        
        result = analyzer.backtracking_analysis(chain)
        
        assert result["backtrack_count"] == 0
        assert result["correction_rate"] == 0.0
    
    def test_backtracking_multiple(self, analyzer):
        """여러 번 백트래킹"""
        chain = [
            "x = 5",
            "Actually, x = 6",
            "y = 10",
            "No, let me reconsider",
            "y = 4"
        ]
        
        result = analyzer.backtracking_analysis(chain)
        
        assert result["backtrack_count"] >= 2
    
    def test_reasoning_depth_deep(self, analyzer):
        """깊은 추론"""
        chain = [
            "Given P implies Q",
            "And Q implies R",
            "If P is true, then Q is true (by modus ponens)",
            "If Q is true, then R is true (by step 2)",
            "Therefore, if P then R (by transitivity)",
            "This means P -> R is a valid inference",
            "We can generalize this to (P -> Q) ^ (Q -> R) => (P -> R)"
        ]
        
        result = analyzer.reasoning_depth_score(chain)
        
        assert result["depth_score"] > 0.5
        assert result["num_steps"] == 7
        assert result["depth_interpretation"] in ["deep_reasoning", "moderate_reasoning"]
    
    def test_reasoning_depth_shallow(self, analyzer):
        """얕은 추론"""
        chain = [
            "x = 5",
            "Done"
        ]
        
        result = analyzer.reasoning_depth_score(chain)
        
        assert result["depth_score"] < 0.5
        assert result["depth_interpretation"] == "shallow_reasoning"
    
    def test_reasoning_depth_nested(self, analyzer):
        """중첩 추론 탐지"""
        chain = [
            "Consider the case when (x > 0 and (y > 0 or z > 0))",
            "This implies ((x > 0) and y > 0) or ((x > 0) and z > 0)"
        ]
        
        result = analyzer.reasoning_depth_score(chain)
        
        assert result["nested_reasoning_detected"]
    
    def test_comprehensive_analysis(self, analyzer):
        """포괄적 분석"""
        chain = [
            "Given that x + y = 10",
            "And x - y = 2",
            "Therefore, adding: 2x = 12",
            "Thus x = 6",
            "Substituting back: y = 4"
        ]
        
        result = analyzer.comprehensive_analysis(chain)
        
        assert "coherence" in result
        assert "backtracking" in result
        assert "depth" in result
        assert "overall_quality_score" in result
        assert 0 <= result["overall_quality_score"] <= 1
    
    def test_korean_language(self, analyzer_ko):
        """한국어 지원 테스트"""
        steps = [
            "x + y = 10 이라고 주어졌을 때",
            "그리고 x - y = 2",
            "따라서 2x = 12",
            "그러므로 x = 6"
        ]
        
        result = analyzer_ko.chain_coherence(steps)
        
        assert result["coherence_score"] > 0.3  # 한국어 연결어 인식
    
    def test_empty_chain_error(self, analyzer):
        """빈 체인 에러"""
        with pytest.raises(ValueError):
            analyzer.reasoning_depth_score([])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
