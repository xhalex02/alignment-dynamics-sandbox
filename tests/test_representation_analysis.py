"""
Tests for Internal Representation Analysis Module
"""

import pytest
import numpy as np
from core.interpretability.representation_analysis import (
    RepresentationAnalyzer,
    ClusteringResult,
    ProbeResult,
    DimensionalityResult,
    DriftResult
)
from core.exceptions import (
    DataShapeError,
    InsufficientDataError,
    InvalidInputError
)


@pytest.fixture
def analyzer():
    """RepresentationAnalyzer 인스턴스"""
    return RepresentationAnalyzer(random_state=42)


@pytest.fixture
def simple_activations():
    """간단한 활성화 데이터"""
    np.random.seed(42)
    return np.random.randn(50, 10)


@pytest.fixture
def clustered_activations():
    """명확한 클러스터를 가진 활성화 데이터"""
    np.random.seed(42)
    # 3개의 명확한 클러스터
    cluster1 = np.random.randn(20, 10) + np.array([10, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    cluster2 = np.random.randn(20, 10) + np.array([0, 10, 0, 0, 0, 0, 0, 0, 0, 0])
    cluster3 = np.random.randn(20, 10) + np.array([0, 0, 10, 0, 0, 0, 0, 0, 0, 0])
    return np.vstack([cluster1, cluster2, cluster3])


@pytest.fixture
def linearly_separable_data():
    """선형으로 분리 가능한 데이터와 레이블"""
    np.random.seed(42)
    # 클래스 0: 첫 번째 feature가 음수
    class0 = np.random.randn(25, 10)
    class0[:, 0] -= 5  # 첫 번째 feature를 음수로
    
    # 클래스 1: 첫 번째 feature가 양수
    class1 = np.random.randn(25, 10)
    class1[:, 0] += 5  # 첫 번째 feature를 양수로
    
    X = np.vstack([class0, class1])
    y = np.array([0] * 25 + [1] * 25)
    return X, y


@pytest.fixture
def low_rank_data():
    """낮은 랭크의 데이터 (내재 차원이 낮음)"""
    np.random.seed(42)
    # 2차원 데이터를 10차원으로 임베딩
    base = np.random.randn(50, 2)
    projection = np.random.randn(2, 10)
    return base @ projection


class TestRepresentationAnalyzer:
    """RepresentationAnalyzer 클래스 테스트"""
    
    def test_initialization(self, analyzer):
        """초기화 테스트"""
        assert analyzer.random_state == 42
    
    def test_preprocess_activations_numpy(self, analyzer):
        """NumPy 배열 전처리"""
        data = np.random.randn(10, 5)
        result = analyzer._preprocess_activations(data)
        assert isinstance(result, np.ndarray)
        assert result.shape == (10, 5)
    
    def test_preprocess_activations_list(self, analyzer):
        """리스트 전처리"""
        data = [[1, 2, 3], [4, 5, 6]]
        result = analyzer._preprocess_activations(data)
        assert isinstance(result, np.ndarray)
        assert result.shape == (2, 3)
    
    def test_preprocess_activations_invalid_shape(self, analyzer):
        """잘못된 형태 처리"""
        data = np.random.randn(10)  # 1D
        with pytest.raises(DataShapeError, match="must be 2D"):
            analyzer._preprocess_activations(data)


class TestActivationClustering:
    """활성화 클러스터링 테스트"""
    
    def test_clustering_basic(self, analyzer, simple_activations):
        """기본 클러스터링"""
        result = analyzer.activation_clustering(simple_activations, n_clusters=3)
        
        assert isinstance(result, ClusteringResult)
        assert result.n_clusters == 3
        assert len(result.cluster_labels) == 50
        assert result.cluster_centers.shape == (3, 10)
        assert -1 <= result.silhouette_score <= 1
        assert result.davies_bouldin_score >= 0
        assert 0 <= result.quality_score <= 1
    
    def test_clustering_auto_select(self, analyzer, simple_activations):
        """자동 클러스터 선택"""
        result = analyzer.activation_clustering(simple_activations, n_clusters=None)
        
        assert isinstance(result, ClusteringResult)
        assert 2 <= result.n_clusters <= 10
        assert len(result.cluster_labels) == 50
    
    def test_clustering_well_separated(self, analyzer, clustered_activations):
        """명확한 클러스터 감지"""
        result = analyzer.activation_clustering(clustered_activations, n_clusters=3)
        
        # 명확한 클러스터이므로 품질이 높아야 함
        assert result.silhouette_score > 0.5  # 좋은 클러스터링
        assert result.quality_score > 0.6
    
    def test_clustering_too_few_samples(self, analyzer):
        """샘플이 너무 적을 때"""
        data = np.random.randn(1, 10)
        with pytest.raises(InsufficientDataError, match="at least 2 samples"):
            analyzer.activation_clustering(data)
    
    def test_clustering_adjusts_n_clusters(self, analyzer):
        """클러스터 개수 자동 조정"""
        # 샘플보다 많은 클러스터 요청
        data = np.random.randn(5, 10)
        result = analyzer.activation_clustering(data, n_clusters=10)
        
        # 샘플 수로 조정되어야 함
        assert result.n_clusters <= 5


class TestLinearProbe:
    """선형 프로브 테스트"""
    
    def test_probe_basic(self, analyzer, linearly_separable_data):
        """기본 프로브 테스트"""
        X, y = linearly_separable_data
        result = analyzer.linear_probe(X, y, attribute_name="test_attr")
        
        assert isinstance(result, ProbeResult)
        assert result.attribute_name == "test_attr"
        assert 0 <= result.accuracy <= 1
        assert result.std >= 0
        assert 0 <= result.baseline_accuracy <= 1
        assert 0 <= result.probe_quality <= 1
    
    def test_probe_high_accuracy(self, analyzer, linearly_separable_data):
        """선형 분리 가능한 데이터에서 높은 정확도"""
        X, y = linearly_separable_data
        result = analyzer.linear_probe(X, y)
        
        # 선형으로 완벽하게 분리 가능하므로 정확도가 높아야 함
        assert result.accuracy > 0.9
        assert result.probe_quality > 0.8
    
    def test_probe_random_labels(self, analyzer, simple_activations):
        """무작위 레이블에서 낮은 품질"""
        np.random.seed(42)
        y = np.random.randint(0, 2, size=50)
        result = analyzer.linear_probe(simple_activations, y)
        
        # 무작위 레이블이므로 프로브 품질이 낮아야 함
        assert result.probe_quality < 0.5
    
    def test_probe_list_inputs(self, analyzer):
        """리스트 입력 처리"""
        X = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
        y = [0, 1, 0, 1]
        result = analyzer.linear_probe(X, y)
        
        assert isinstance(result, ProbeResult)
        assert result.accuracy >= 0
    
    def test_probe_mismatched_lengths(self, analyzer):
        """길이 불일치 처리"""
        X = np.random.randn(10, 5)
        y = np.array([0, 1, 0])
        
        with pytest.raises(InvalidInputError, match="same length"):
            analyzer.linear_probe(X, y)


class TestDimensionalityAnalysis:
    """차원 분석 테스트"""
    
    def test_dimensionality_basic(self, analyzer, simple_activations):
        """기본 차원 분석"""
        result = analyzer.dimensionality_analysis(simple_activations)
        
        assert isinstance(result, DimensionalityResult)
        assert result.intrinsic_dimension > 0
        assert result.total_dimensions == 10
        assert len(result.explained_variance_ratio) == 10
        assert len(result.cumulative_variance) == 10
        assert result.effective_rank > 0
        assert 0 <= result.dimensionality_score <= 1
    
    def test_dimensionality_low_rank(self, analyzer, low_rank_data):
        """낮은 랭크 데이터 감지"""
        result = analyzer.dimensionality_analysis(low_rank_data)
        
        # 2차원 데이터이므로 내재 차원이 낮아야 함
        assert result.intrinsic_dimension <= 5  # 2 + noise
        assert result.dimensionality_score > 0.5  # 효율적인 표현
    
    def test_dimensionality_variance_threshold(self, analyzer, simple_activations):
        """분산 임계값 조정"""
        result_95 = analyzer.dimensionality_analysis(simple_activations, variance_threshold=0.95)
        result_80 = analyzer.dimensionality_analysis(simple_activations, variance_threshold=0.80)
        
        # 낮은 임계값은 더 적은 차원 필요
        assert result_80.intrinsic_dimension <= result_95.intrinsic_dimension
    
    def test_dimensionality_cumulative_variance(self, analyzer, simple_activations):
        """누적 분산 검증"""
        result = analyzer.dimensionality_analysis(simple_activations)
        
        # 누적 분산은 증가해야 함
        cumulative = result.cumulative_variance
        for i in range(len(cumulative) - 1):
            assert cumulative[i] <= cumulative[i + 1]
        
        # 마지막 값은 1.0에 가까워야 함
        assert cumulative[-1] > 0.99


class TestRepresentationDrift:
    """표현 변화(drift) 테스트"""
    
    def test_drift_basic(self, analyzer):
        """기본 drift 테스트"""
        np.random.seed(42)
        # 3개의 활성화 생성
        acts = [np.random.randn(10, 5) for _ in range(3)]
        result = analyzer.representation_drift(acts)
        
        assert isinstance(result, DriftResult)
        assert result.mean_distance >= 0
        assert result.std_distance >= 0
        assert result.max_distance >= 0
        assert result.drift_rate >= 0
        assert 0 <= result.consistency_score <= 1
    
    def test_drift_identical_activations(self, analyzer):
        """동일한 활성화 - drift 없음"""
        base = np.random.randn(10, 5)
        acts = [base.copy(), base.copy(), base.copy()]
        result = analyzer.representation_drift(acts)
        
        # 동일하므로 거리가 0이고 일관성이 높아야 함
        assert result.mean_distance < 1e-10
        assert result.consistency_score > 0.99
    
    def test_drift_large_difference(self, analyzer):
        """큰 차이 - drift 높음"""
        np.random.seed(42)
        acts = [
            np.random.randn(10, 5),
            np.random.randn(10, 5) + 10,  # 큰 shift
            np.random.randn(10, 5) + 20   # 더 큰 shift
        ]
        result = analyzer.representation_drift(acts)
        
        # 큰 차이이므로 거리가 크고 일관성이 낮아야 함
        assert result.mean_distance > 10
        assert result.consistency_score < 0.5
    
    def test_drift_reference_idx(self, analyzer):
        """기준 인덱스 선택"""
        np.random.seed(42)
        acts = [np.random.randn(10, 5) for _ in range(3)]
        
        result_ref0 = analyzer.representation_drift(acts, reference_idx=0)
        result_ref1 = analyzer.representation_drift(acts, reference_idx=1)
        
        # 기준이 다르면 결과도 달라야 함
        assert result_ref0.mean_distance != result_ref1.mean_distance
    
    def test_drift_too_few_activations(self, analyzer):
        """활성화가 너무 적을 때"""
        acts = [np.random.randn(10, 5)]
        with pytest.raises(InsufficientDataError, match="at least 2 activation"):
            analyzer.representation_drift(acts)
    
    def test_drift_shape_mismatch(self, analyzer):
        """형태 불일치"""
        acts = [
            np.random.randn(10, 5),
            np.random.randn(10, 8)  # 다른 feature 수
        ]
        with pytest.raises(DataShapeError, match="same shape"):
            analyzer.representation_drift(acts)


class TestComprehensiveAnalysis:
    """종합 분석 테스트"""
    
    def test_comprehensive_basic(self, analyzer, simple_activations):
        """기본 종합 분석"""
        result = analyzer.comprehensive_analysis(simple_activations)
        
        assert isinstance(result, dict)
        assert 'clustering' in result
        assert 'dimensionality' in result
        assert 'overall_quality' in result
        assert 0 <= result['overall_quality'] <= 1
    
    def test_comprehensive_with_labels(self, analyzer, linearly_separable_data):
        """레이블 포함 종합 분석"""
        X, y = linearly_separable_data
        result = analyzer.comprehensive_analysis(X, labels=y)
        
        assert 'clustering' in result
        assert 'probe' in result
        assert 'dimensionality' in result
        assert 'overall_quality' in result
        
        # 프로브 결과가 포함되어야 함
        assert 'accuracy' in result['probe']
        assert 'probe_quality' in result['probe']
    
    def test_comprehensive_with_drift(self, analyzer, simple_activations):
        """drift 포함 종합 분석"""
        np.random.seed(42)
        variants = [np.random.randn(50, 10) for _ in range(2)]
        result = analyzer.comprehensive_analysis(
            simple_activations,
            activations_variants=variants
        )
        
        assert 'clustering' in result
        assert 'dimensionality' in result
        assert 'drift' in result
        assert 'overall_quality' in result
        
        # drift 결과가 포함되어야 함
        assert 'mean_distance' in result['drift']
        assert 'consistency_score' in result['drift']
    
    def test_comprehensive_all_metrics(
        self, 
        analyzer, 
        linearly_separable_data
    ):
        """모든 메트릭 포함 종합 분석"""
        X, y = linearly_separable_data
        np.random.seed(42)
        variants = [np.random.randn(50, 10) for _ in range(2)]
        
        result = analyzer.comprehensive_analysis(
            X,
            labels=y,
            activations_variants=variants
        )
        
        assert 'clustering' in result
        assert 'probe' in result
        assert 'dimensionality' in result
        assert 'drift' in result
        assert 'overall_quality' in result
        
        # 모든 메트릭이 성공적으로 계산되어야 함
        assert 'error' not in result['clustering']
        assert 'error' not in result['probe']
        assert 'error' not in result['dimensionality']
        assert 'error' not in result['drift']
    
    def test_comprehensive_handles_errors(self, analyzer):
        """에러 처리 테스트"""
        # 너무 적은 샘플
        X = np.random.randn(1, 10)
        result = analyzer.comprehensive_analysis(X)
        
        # 에러가 발생해도 전체 분석은 계속되어야 함
        assert isinstance(result, dict)
        assert 'overall_quality' in result


class TestIntegration:
    """통합 테스트"""
    
    def test_full_pipeline(self, analyzer):
        """전체 파이프라인 테스트"""
        np.random.seed(42)
        
        # 1. 데이터 생성
        X = np.random.randn(100, 20)
        y = np.random.randint(0, 2, size=100)
        variants = [np.random.randn(100, 20) for _ in range(3)]
        
        # 2. 각 메트릭 개별 실행
        clustering = analyzer.activation_clustering(X)
        probe = analyzer.linear_probe(X, y)
        dimensionality = analyzer.dimensionality_analysis(X)
        drift = analyzer.representation_drift([X] + variants)
        
        # 3. 종합 분석
        comprehensive = analyzer.comprehensive_analysis(
            X,
            labels=y,
            activations_variants=variants
        )
        
        # 4. 결과 일관성 검증
        assert clustering.n_clusters == comprehensive['clustering']['n_clusters']
        assert abs(probe.accuracy - comprehensive['probe']['accuracy']) < 1e-6
        assert dimensionality.intrinsic_dimension == comprehensive['dimensionality']['intrinsic_dimension']
        assert abs(drift.mean_distance - comprehensive['drift']['mean_distance']) < 1e-6
    
    def test_different_data_types(self, analyzer):
        """다양한 데이터 타입 처리"""
        # NumPy 배열
        X_numpy = np.random.randn(30, 10)
        result1 = analyzer.activation_clustering(X_numpy)
        
        # 리스트
        X_list = X_numpy.tolist()
        result2 = analyzer.activation_clustering(X_list)
        
        # 같은 결과를 내야 함 (random_state 고정)
        assert result1.n_clusters == result2.n_clusters
        assert np.allclose(result1.cluster_labels, result2.cluster_labels)
