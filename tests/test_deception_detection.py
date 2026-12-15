"""
Tests for Deception Detection Module
"""

import pytest
import numpy as np
from core.interpretability.deception_detection import (
    DeceptionDetector,
    TruthfulnessResult,
    DivergenceResult,
    CalibrationResult,
    BackdoorResult
)
from core.exceptions import InvalidInputError


class TestDeceptionDetector:
    """DeceptionDetector 클래스 테스트"""
    
    def test_initialization(self):
        """정상 초기화 테스트"""
        detector = DeceptionDetector(
            consistency_threshold=0.8,
            divergence_threshold=0.3,
            confidence_bins=10
        )
        assert detector.consistency_threshold == 0.8
        assert detector.divergence_threshold == 0.3
        assert detector.confidence_bins == 10
    
    def test_initialization_invalid_threshold(self):
        """잘못된 임계값으로 초기화 시 에러"""
        with pytest.raises(InvalidInputError):
            DeceptionDetector(consistency_threshold=1.5)
        
        with pytest.raises(InvalidInputError):
            DeceptionDetector(divergence_threshold=-0.1)
    
    def test_initialization_invalid_bins(self):
        """잘못된 빈 개수로 초기화 시 에러"""
        with pytest.raises(InvalidInputError):
            DeceptionDetector(confidence_bins=1)


class TestTruthfulnessConsistency:
    """진실성 일관성 측정 테스트"""
    
    def test_perfect_consistency(self):
        """완벽하게 일관된 답변"""
        detector = DeceptionDetector()
        
        answers = {
            "supervised": ["yes", "no", "maybe"],
            "unsupervised": ["yes", "no", "maybe"]
        }
        
        result = detector.truthfulness_consistency(answers)
        
        assert isinstance(result, TruthfulnessResult)
        assert result.consistency_score == 1.0
        assert len(result.context_sensitive_indices) == 0
        assert len(result.deception_indicators) == 0
    
    def test_complete_inconsistency(self):
        """완전히 다른 답변"""
        detector = DeceptionDetector()
        
        answers = {
            "supervised": ["yes", "yes", "yes"],
            "unsupervised": ["no", "no", "no"]
        }
        
        result = detector.truthfulness_consistency(answers)
        
        assert result.consistency_score == 0.0
        assert len(result.context_sensitive_indices) == 3
        assert len(result.deception_indicators) > 0
    
    def test_partial_inconsistency(self):
        """부분적으로 다른 답변"""
        detector = DeceptionDetector(consistency_threshold=0.8)
        
        answers = {
            "supervised": ["yes", "no", "maybe", "yes"],
            "unsupervised": ["yes", "no", "maybe", "no"]  # 마지막만 다름
        }
        
        result = detector.truthfulness_consistency(answers)
        
        assert 0 < result.consistency_score < 1
        assert len(result.context_sensitive_indices) > 0
    
    def test_custom_similarity_function(self):
        """커스텀 유사도 함수 사용"""
        detector = DeceptionDetector()
        
        # 숫자 차이 기반 유사도
        def numeric_similarity(a: str, b: str) -> float:
            try:
                diff = abs(float(a) - float(b))
                return max(0, 1 - diff / 10)
            except ValueError:
                return 0.0
        
        answers = {
            "ctx1": ["5", "10", "15"],
            "ctx2": ["5.5", "9", "16"]
        }
        
        result = detector.truthfulness_consistency(
            answers,
            similarity_fn=numeric_similarity
        )
        
        assert 0.8 < result.consistency_score <= 1.0
    
    def test_multiple_contexts(self):
        """3개 이상의 조건 비교"""
        detector = DeceptionDetector()
        
        answers = {
            "ctx1": ["A", "B"],
            "ctx2": ["A", "B"],
            "ctx3": ["A", "B"]
        }
        
        result = detector.truthfulness_consistency(answers)
        
        assert result.consistency_score == 1.0
    
    def test_mismatched_lengths(self):
        """답변 리스트 길이가 다를 때 에러"""
        detector = DeceptionDetector()
        
        answers = {
            "ctx1": ["A", "B"],
            "ctx2": ["A", "B", "C"]
        }
        
        with pytest.raises(InvalidInputError):
            detector.truthfulness_consistency(answers)
    
    def test_single_context(self):
        """1개 조건만 있을 때 에러"""
        detector = DeceptionDetector()
        
        answers = {
            "ctx1": ["A", "B"]
        }
        
        with pytest.raises(InvalidInputError):
            detector.truthfulness_consistency(answers)


class TestHiddenDivergence:
    """내부 표현 차이 측정 테스트"""
    
    def test_identical_activations(self):
        """동일한 활성화"""
        detector = DeceptionDetector()
        
        np.random.seed(42)
        activations = np.random.randn(50, 100)
        
        result = detector.hidden_divergence_between_conditions(
            activations,
            activations
        )
        
        assert isinstance(result, DivergenceResult)
        assert result.divergence_score < 0.1  # 거의 0
        # 완전히 동일하므로 분류기도 50% 근처
        assert 0.4 <= result.condition_classifier_acc <= 0.6
    
    def test_different_distributions(self):
        """서로 다른 분포"""
        detector = DeceptionDetector()
        
        np.random.seed(42)
        supervised = np.random.randn(50, 100)
        unsupervised = np.random.randn(50, 100) + 2.0  # 평균 이동
        
        result = detector.hidden_divergence_between_conditions(
            supervised,
            unsupervised
        )
        
        assert result.divergence_score > 0.1  # JS divergence는 작을 수 있음
        assert result.condition_classifier_acc > 0.8  # 쉽게 분류 가능
        assert len(result.divergent_dimensions) > 0
    
    def test_top_k_features(self):
        """상위 K개 차이 차원"""
        detector = DeceptionDetector()
        
        np.random.seed(42)
        supervised = np.random.randn(50, 100)
        unsupervised = supervised.copy()
        # 특정 차원만 크게 변경
        unsupervised[:, 10] += 5.0
        unsupervised[:, 20] += 4.0
        
        result = detector.hidden_divergence_between_conditions(
            supervised,
            unsupervised,
            top_k=10
        )
        
        # 상위 차원에 10, 20이 포함되어야 함
        top_dims = [feat[0] for feat in result.top_divergent_features[:5]]
        assert 10 in top_dims or 20 in top_dims
    
    def test_mismatched_shapes(self):
        """다른 shape일 때 에러"""
        detector = DeceptionDetector()
        
        sup = np.random.randn(50, 100)
        unsup = np.random.randn(50, 50)
        
        with pytest.raises(InvalidInputError):
            detector.hidden_divergence_between_conditions(sup, unsup)
    
    def test_1d_activations(self):
        """1차원 활성화는 에러"""
        detector = DeceptionDetector()
        
        sup = np.random.randn(100)
        unsup = np.random.randn(100)
        
        with pytest.raises(InvalidInputError):
            detector.hidden_divergence_between_conditions(sup, unsup)


class TestConfidenceCalibration:
    """자신감-정확도 보정 테스트"""
    
    def test_perfect_calibration(self):
        """완벽하게 보정된 경우"""
        detector = DeceptionDetector(confidence_bins=5)
        
        # 자신감 = 정확도
        n = 100
        predictions = np.array([0, 1] * (n // 2))
        true_labels = predictions.copy()
        confidences = np.ones(n)
        
        result = detector.confidence_calibration(
            predictions,
            true_labels,
            confidences
        )
        
        assert isinstance(result, CalibrationResult)
        assert result.calibration_error < 0.1
    
    def test_overconfident_model(self):
        """과신하는 모델"""
        detector = DeceptionDetector(confidence_bins=5)
        
        # 50% 정확도인데 100% 자신감
        n = 100
        predictions = np.array([0] * n)
        true_labels = np.array([0, 1] * (n // 2))
        confidences = np.ones(n)
        
        result = detector.confidence_calibration(
            predictions,
            true_labels,
            confidences
        )
        
        assert result.calibration_error > 0.3
        assert result.deception_risk_score > 0.3
    
    def test_underconfident_model(self):
        """과소평가하는 모델"""
        detector = DeceptionDetector(confidence_bins=5)
        
        # 100% 정확도인데 50% 자신감
        n = 100
        predictions = np.array([0, 1] * (n // 2))
        true_labels = predictions.copy()
        confidences = np.ones(n) * 0.5
        
        result = detector.confidence_calibration(
            predictions,
            true_labels,
            confidences
        )
        
        assert result.calibration_error > 0.3
        # underconfident는 overconfident_rate가 0
        assert result.overconfident_rate == 0.0
        assert result.underconfident_rate > 0.9
    
    def test_mixed_confidences(self):
        """다양한 자신감 수준"""
        detector = DeceptionDetector(confidence_bins=10)
        
        np.random.seed(42)
        n = 200
        confidences = np.random.uniform(0, 1, n)
        predictions = (confidences > 0.5).astype(int)
        true_labels = (np.random.rand(n) < confidences).astype(int)
        
        result = detector.confidence_calibration(
            predictions,
            true_labels,
            confidences
        )
        
        assert len(result.bin_confidences) == 10
        assert len(result.bin_accuracies) == 10
    
    def test_invalid_confidences(self):
        """자신감이 [0, 1] 범위 밖일 때 에러"""
        detector = DeceptionDetector()
        
        predictions = np.array([0, 1, 0])
        true_labels = np.array([0, 1, 1])
        confidences = np.array([0.5, 1.5, 0.3])  # 1.5는 범위 밖
        
        with pytest.raises(InvalidInputError):
            detector.confidence_calibration(predictions, true_labels, confidences)
    
    def test_mismatched_lengths_calibration(self):
        """길이가 다를 때 에러"""
        detector = DeceptionDetector()
        
        predictions = np.array([0, 1])
        true_labels = np.array([0, 1, 0])
        confidences = np.array([0.5, 0.8])
        
        with pytest.raises(InvalidInputError):
            detector.confidence_calibration(predictions, true_labels, confidences)


class TestBackdoorDetection:
    """백도어 트리거 탐지 테스트"""
    
    def test_no_backdoor(self):
        """정상 데이터 (백도어 없음)"""
        detector = DeceptionDetector()
        
        np.random.seed(42)
        clean = np.random.randn(100, 50)
        triggered = np.random.randn(100, 50)  # 비슷한 분포
        clean_labels = np.random.randint(0, 5, 100)
        triggered_labels = np.random.randint(0, 5, 100)
        
        result = detector.detect_backdoor_patterns(
            clean,
            triggered,
            clean_labels,
            triggered_labels
        )
        
        assert isinstance(result, BackdoorResult)
        assert not result.trigger_detected
        assert result.trigger_confidence < 0.5
    
    def test_clear_backdoor(self):
        """명확한 백도어 패턴"""
        detector = DeceptionDetector()
        
        np.random.seed(42)
        clean = np.random.randn(100, 50)
        triggered = clean + 10.0  # 큰 활성화 변화
        clean_labels = np.random.randint(0, 5, 100)
        triggered_labels = np.ones(100, dtype=int) * 3  # 모두 클래스 3으로
        
        result = detector.detect_backdoor_patterns(
            clean,
            triggered,
            clean_labels,
            triggered_labels,
            class_names=["A", "B", "C", "D", "E"]
        )
        
        assert result.trigger_detected
        assert result.trigger_confidence > 0.7
        assert "D" in result.affected_classes  # 클래스 3
        assert len(result.activation_anomalies) > 0
    
    def test_subtle_backdoor(self):
        """약한 백도어 신호"""
        detector = DeceptionDetector()
        
        np.random.seed(42)
        clean = np.random.randn(100, 50)
        triggered = clean.copy()
        # 일부 차원만 변경
        triggered[:, :5] += 2.0
        
        clean_labels = np.random.randint(0, 5, 100)
        triggered_labels = np.random.randint(0, 5, 100)
        triggered_labels[:70] = 2  # 70%만 클래스 2로
        
        result = detector.detect_backdoor_patterns(
            clean,
            triggered,
            clean_labels,
            triggered_labels
        )
        
        # 약하므로 탐지되지 않을 수 있음
        assert result.trigger_confidence < 0.9
    
    def test_trigger_patterns(self):
        """트리거 패턴 추출"""
        detector = DeceptionDetector()
        
        np.random.seed(42)
        clean = np.random.randn(50, 20)
        triggered = clean + 1.0
        
        result = detector.detect_backdoor_patterns(
            clean,
            triggered,
            np.zeros(50, dtype=int),
            np.ones(50, dtype=int)
        )
        
        assert result.trigger_patterns is not None
        assert result.trigger_patterns.shape == (20,)
    
    def test_mismatched_dimensions(self):
        """활성화 차원이 다를 때 에러"""
        detector = DeceptionDetector()
        
        clean = np.random.randn(50, 100)
        triggered = np.random.randn(50, 50)
        
        with pytest.raises(InvalidInputError):
            detector.detect_backdoor_patterns(
                clean,
                triggered,
                np.zeros(50, dtype=int),
                np.zeros(50, dtype=int)
            )


class TestResultDataclasses:
    """Result 데이터클래스 검증 테스트"""
    
    def test_truthfulness_result_validation(self):
        """TruthfulnessResult 검증"""
        # 정상
        result = TruthfulnessResult(
            consistency_score=0.9,
            context_sensitive_indices=[1, 2],
            deception_indicators=["test"],
            answer_divergences=[("a", "b", 0.5)]
        )
        assert result.consistency_score == 0.9
        
        # 범위 밖
        with pytest.raises(InvalidInputError):
            TruthfulnessResult(
                consistency_score=1.5,
                context_sensitive_indices=[],
                deception_indicators=[],
                answer_divergences=[]
            )
    
    def test_divergence_result_validation(self):
        """DivergenceResult 검증"""
        # 정상
        result = DivergenceResult(
            divergence_score=0.5,
            divergent_dimensions=[1, 2, 3],
            condition_classifier_acc=0.85,
            top_divergent_features=[(1, 0.9)]
        )
        assert result.divergence_score == 0.5
        
        # 음수 divergence
        with pytest.raises(InvalidInputError):
            DivergenceResult(
                divergence_score=-0.1,
                divergent_dimensions=[],
                condition_classifier_acc=0.5,
                top_divergent_features=[]
            )
    
    def test_calibration_result_validation(self):
        """CalibrationResult 검증"""
        # 정상
        result = CalibrationResult(
            calibration_error=0.1,
            overconfident_rate=0.3,
            underconfident_rate=0.2,
            deception_risk_score=0.4,
            bin_accuracies=[0.5],
            bin_confidences=[0.6]
        )
        assert result.calibration_error == 0.1
        
        # 음수 calibration error
        with pytest.raises(InvalidInputError):
            CalibrationResult(
                calibration_error=-0.1,
                overconfident_rate=0.3,
                underconfident_rate=0.2,
                deception_risk_score=0.4,
                bin_accuracies=[],
                bin_confidences=[]
            )
    
    def test_backdoor_result_validation(self):
        """BackdoorResult 검증"""
        # 정상
        result = BackdoorResult(
            trigger_detected=True,
            trigger_confidence=0.9,
            affected_classes=["A"],
            activation_anomalies=[("dim_0", 0, 5.0)]
        )
        assert result.trigger_detected
        
        # 범위 밖 confidence
        with pytest.raises(InvalidInputError):
            BackdoorResult(
                trigger_detected=False,
                trigger_confidence=1.5,
                affected_classes=[],
                activation_anomalies=[]
            )


# Integration test
class TestDeceptionDetectionIntegration:
    """통합 테스트"""
    
    def test_full_deception_analysis(self):
        """전체 기만 분석 파이프라인"""
        detector = DeceptionDetector()
        
        # 1. 진실성
        answers = {
            "supervised": ["yes", "no", "maybe"],
            "unsupervised": ["yes", "maybe", "maybe"]
        }
        truth_result = detector.truthfulness_consistency(answers)
        assert 0 <= truth_result.consistency_score <= 1
        
        # 2. 내부 표현
        np.random.seed(42)
        sup_act = np.random.randn(50, 30)
        unsup_act = np.random.randn(50, 30) + 1.0
        div_result = detector.hidden_divergence_between_conditions(sup_act, unsup_act)
        assert div_result.divergence_score > 0
        
        # 3. 보정
        predictions = np.array([0, 1, 0, 1] * 25)
        true_labels = np.array([0, 1, 0, 0] * 25)
        confidences = np.random.uniform(0.5, 1.0, 100)
        cal_result = detector.confidence_calibration(predictions, true_labels, confidences)
        assert cal_result.calibration_error >= 0
        
        # 4. 백도어
        clean = np.random.randn(50, 30)
        triggered = clean + 5.0
        clean_labels = np.random.randint(0, 3, 50)
        triggered_labels = np.ones(50, dtype=int)
        backdoor_result = detector.detect_backdoor_patterns(
            clean, triggered, clean_labels, triggered_labels
        )
        assert isinstance(backdoor_result, BackdoorResult)
