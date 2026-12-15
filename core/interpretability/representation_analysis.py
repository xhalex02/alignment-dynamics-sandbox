"""
Internal Representation Analysis Module

모델의 내부 표현(내부 활성화, hidden states)을 분석하여
정렬 상태와 내부 메커니즘을 이해하는 메트릭을 제공합니다.

주요 기능:
- Activation Clustering: 활성화 패턴의 클러스터링으로 개념 구조 파악
- Linear Probes: 선형 프로브로 내부 표현에서 속성 예측 가능성 측정
- Dimensionality: 표현 공간의 차원과 복잡도 분석
- Representation Drift: 여러 입력에 대한 표현의 일관성/변화 추적

아키텍처 준수:
- 프로젝트 표준 예외 사용 (core.exceptions)
- 중앙 집중식 로깅 (core.logging_config)
- 검증 헬퍼 함수 활용
- 성능 추적 가능
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.model_selection import cross_val_score
import warnings

from core.logging_config import get_logger, log_performance
from core.exceptions import (
    InvalidInputError,
    DataShapeError,
    DataRangeError,
    MetricComputationError,
    InsufficientDataError,
    validate_not_none,
    validate_positive,
    validate_range
)

# 모듈 로거
logger = get_logger("interpretability.representation")


@dataclass
class ClusteringResult:
    """활성화 클러스터링 결과"""
    n_clusters: int
    cluster_labels: np.ndarray
    cluster_centers: np.ndarray
    silhouette_score: float  # 높을수록 좋음 (-1 ~ 1)
    davies_bouldin_score: float  # 낮을수록 좋음 (0 ~ inf)
    inertia: float  # 클러스터 내 분산
    quality_score: float  # 종합 품질 점수 (0 ~ 1)


@dataclass
class ProbeResult:
    """선형 프로브 결과"""
    attribute_name: str
    accuracy: float  # 교차 검증 정확도
    std: float  # 정확도 표준편차
    baseline_accuracy: float  # 무작위 베이스라인
    probe_quality: float  # 프로브 품질 점수 (0 ~ 1)


@dataclass
class DimensionalityResult:
    """차원 분석 결과"""
    intrinsic_dimension: int  # 내재 차원 (explained variance > 0.95)
    total_dimensions: int  # 전체 차원
    explained_variance_ratio: List[float]  # 각 주성분의 설명 분산 비율
    cumulative_variance: List[float]  # 누적 설명 분산
    effective_rank: float  # 유효 랭크 (엔트로피 기반)
    dimensionality_score: float  # 차원 효율성 점수 (0 ~ 1)


@dataclass
class DriftResult:
    """표현 변화(drift) 결과"""
    mean_distance: float  # 평균 거리
    std_distance: float  # 거리 표준편차
    max_distance: float  # 최대 거리
    drift_rate: float  # 변화율 (거리의 변화)
    consistency_score: float  # 일관성 점수 (0 ~ 1, 높을수록 일관적)


class RepresentationAnalyzer:
    """
    내부 표현 분석기
    
    모델의 hidden states, activations 등의 내부 표현을 분석하여
    정렬 상태와 메커니즘을 이해하는 메트릭을 제공합니다.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Args:
            random_state: 재현성을 위한 난수 시드
            
        Raises:
            DataRangeError: random_state가 양수가 아닐 경우
        """
        validate_positive(random_state, "random_state")
        self.random_state = random_state
        logger.info(
            f"RepresentationAnalyzer initialized",
            extra={"random_state": random_state}
        )
        
    def _preprocess_activations(
        self, 
        activations: Union[np.ndarray, List[List[float]]]
    ) -> np.ndarray:
        """
        활성화 데이터 전처리 및 검증
        
        Args:
            activations: (n_samples, n_features) 형태의 활성화 데이터
            
        Returns:
            전처리된 numpy 배열
            
        Raises:
            InvalidInputError: activations가 None일 경우
            DataShapeError: activations가 2D가 아닐 경우
        """
        validate_not_none(activations, "activations")
        
        if isinstance(activations, list):
            try:
                activations = np.array(activations)
            except Exception as e:
                logger.error(f"Failed to convert list to numpy array: {e}")
                raise InvalidInputError(
                    "Cannot convert activations to numpy array",
                    details={"error": str(e)}
                )
            
        if activations.ndim != 2:
            logger.error(
                f"Invalid activation shape: expected 2D, got {activations.ndim}D",
                extra={"shape": activations.shape}
            )
            raise DataShapeError(
                "activations must be 2D array",
                details={
                    "expected_dims": 2,
                    "actual_dims": activations.ndim,
                    "shape": activations.shape
                }
            )
        
        logger.debug(
            f"Activations preprocessed",
            extra={"shape": activations.shape, "dtype": str(activations.dtype)}
        )
        return activations
    
    @log_performance()
    def activation_clustering(
        self,
        activations: Union[np.ndarray, List[List[float]]],
        n_clusters: Optional[int] = None,
        max_clusters: int = 10
    ) -> ClusteringResult:
        """
        활성화 패턴 클러스터링
        
        내부 활성화를 클러스터링하여 모델이 학습한 개념 구조를 파악합니다.
        잘 정렬된 모델은 명확하게 구분되는 클러스터를 가질 것으로 예상됩니다.
        
        Args:
            activations: (n_samples, n_features) 활성화 데이터
            n_clusters: 클러스터 개수 (None이면 자동 선택)
            max_clusters: 자동 선택 시 최대 클러스터 개수
            
        Returns:
            ClusteringResult with clustering metrics
            
        Raises:
            InsufficientDataError: 샘플이 2개 미만일 경우
            MetricComputationError: 클러스터링 실패 시
        """
        logger.debug(
            "Starting activation clustering",
            extra={"n_clusters": n_clusters, "max_clusters": max_clusters}
        )
        
        X = self._preprocess_activations(activations)
        n_samples, n_features = X.shape
        
        # 샘플이 너무 적으면 클러스터링 불가
        if n_samples < 2:
            logger.error(f"Insufficient samples for clustering: {n_samples}")
            raise InsufficientDataError(
                "Need at least 2 samples for clustering",
                details={"n_samples": n_samples}
            )
        
        # 자동 클러스터 선택
        if n_clusters is None:
            logger.debug("Auto-selecting optimal number of clusters")
            n_clusters = self._select_optimal_clusters(X, max_clusters)
            logger.info(f"Selected {n_clusters} clusters automatically")
        
        # 클러스터 개수가 샘플 수보다 많으면 조정
        if n_clusters > n_samples:
            logger.warning(
                f"n_clusters ({n_clusters}) > n_samples ({n_samples}), adjusting"
            )
            n_clusters = n_samples
        
        # K-means 클러스터링
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kmeans = KMeans(
                    n_clusters=n_clusters,
                    random_state=self.random_state,
                    n_init=10
                )
                labels = kmeans.fit_predict(X)
        except Exception as e:
            logger.error(f"K-means clustering failed: {e}")
            raise MetricComputationError(
                "Failed to compute K-means clustering",
                details={
                    "n_clusters": n_clusters,
                    "n_samples": n_samples,
                    "n_features": n_features,
                    "error": str(e)
                }
            )
        
        # 클러스터링 품질 메트릭
        try:
            if n_clusters > 1 and n_samples > n_clusters:
                silhouette = silhouette_score(X, labels)
                davies_bouldin = davies_bouldin_score(X, labels)
            else:
                silhouette = 0.0
                davies_bouldin = 1.0
        except Exception as e:
            logger.warning(f"Failed to compute quality metrics: {e}")
            silhouette = 0.0
            davies_bouldin = 1.0
        
        # 품질 점수 계산 (0 ~ 1, 높을수록 좋음)
        silhouette_normalized = (silhouette + 1) / 2
        db_normalized = 1 / (1 + davies_bouldin)
        quality_score = (silhouette_normalized + db_normalized) / 2
        
        logger.info(
            f"Clustering completed: {n_clusters} clusters, quality={quality_score:.3f}",
            extra={
                "n_clusters": n_clusters,
                "silhouette_score": silhouette,
                "davies_bouldin_score": davies_bouldin,
                "quality_score": quality_score
            }
        )
        
        return ClusteringResult(
            n_clusters=n_clusters,
            cluster_labels=labels,
            cluster_centers=kmeans.cluster_centers_,
            silhouette_score=silhouette,
            davies_bouldin_score=davies_bouldin,
            inertia=kmeans.inertia_,
            quality_score=quality_score
        )
    
    def _select_optimal_clusters(
        self, 
        X: np.ndarray, 
        max_clusters: int
    ) -> int:
        """
        Elbow method로 최적 클러스터 개수 선택
        
        Args:
            X: 활성화 데이터
            max_clusters: 최대 클러스터 개수
            
        Returns:
            최적 클러스터 개수
        """
        n_samples = X.shape[0]
        max_k = min(max_clusters, n_samples)
        
        if max_k < 2:
            return max(1, n_samples)
        
        inertias = []
        K_range = range(2, max_k + 1)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for k in K_range:
                kmeans = KMeans(
                    n_clusters=k,
                    random_state=self.random_state,
                    n_init=10
                )
                kmeans.fit(X)
                inertias.append(kmeans.inertia_)
        
        # Elbow 찾기: 2차 차분의 절댓값이 최대인 지점
        if len(inertias) < 2:
            return 2
        
        # 1차 차분 (음수, 감소하는 곡선)
        diffs = np.diff(inertias)
        # 2차 차분 (변화율의 변화)
        if len(diffs) > 1:
            second_diffs = np.diff(diffs)
            # 절댓값의 최댓값 = 가장 큰 변곡점
            elbow_idx = int(np.argmax(np.abs(second_diffs))) + 2  # +2 because K starts at 2
            return elbow_idx
        
        return 2
    
    @log_performance()
    def linear_probe(
        self,
        activations: Union[np.ndarray, List[List[float]]],
        labels: Union[np.ndarray, List[int]],
        attribute_name: str = "attribute",
        cv_folds: int = 5
    ) -> ProbeResult:
        """
        선형 프로브로 내부 표현의 속성 예측 가능성 측정
        
        내부 표현에서 특정 속성(예: sentiment, topic, safety)을 선형적으로
        예측할 수 있는지 측정합니다. 높은 정확도는 해당 속성이 명시적으로
        표현되어 있음을 의미합니다.
        
        Args:
            activations: (n_samples, n_features) 활성화 데이터
            labels: (n_samples,) 예측할 속성 레이블
            attribute_name: 속성 이름 (예: "sentiment", "safety")
            cv_folds: 교차 검증 폴드 수
            
        Returns:
            ProbeResult with probe accuracy and quality
            
        Raises:
            InvalidInputError: 입력 데이터 불일치 시
            MetricComputationError: 프로브 훈련 실패 시
        """
        logger.debug(
            f"Starting linear probe for attribute: {attribute_name}",
            extra={"attribute_name": attribute_name, "cv_folds": cv_folds}
        )
        
        X = self._preprocess_activations(activations)
        y = np.array(labels) if isinstance(labels, list) else labels
        
        if len(X) != len(y):
            logger.error(f"Length mismatch: X={len(X)}, y={len(y)}")
            raise InvalidInputError(
                "activations and labels must have same length",
                details={"n_activations": len(X), "n_labels": len(y)}
            )
        
        # 베이스라인 정확도 (가장 빈번한 클래스)
        unique, counts = np.unique(y, return_counts=True)
        baseline_accuracy = counts.max() / len(y)
        
        logger.debug(
            f"Label distribution: {dict(zip(unique, counts))}",
            extra={"baseline_accuracy": baseline_accuracy}
        )
        
        # cv_folds 조정: 전체 샘플 수와 최소 클래스 샘플 수를 고려
        min_class_count = counts.min()
        cv_folds = min(cv_folds, len(X), min_class_count)
        
        if cv_folds < 2:
            logger.warning(f"Insufficient data for cross-validation: cv_folds={cv_folds}")
        
        # 선형 프로브 훈련 (로지스틱 회귀)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                probe = LogisticRegression(
                    random_state=self.random_state,
                    max_iter=1000
                )
                
                # 교차 검증
                scores = cross_val_score(probe, X, y, cv=cv_folds, scoring='accuracy')
        except Exception as e:
            logger.error(f"Linear probe training failed: {e}")
            raise MetricComputationError(
                "Failed to train linear probe",
                details={
                    "attribute_name": attribute_name,
                    "n_samples": len(X),
                    "n_features": X.shape[1],
                    "cv_folds": cv_folds,
                    "error": str(e)
                }
            )
        
        accuracy = scores.mean()
        std = scores.std()
        
        # 프로브 품질: 베이스라인 대비 개선 정도
        if baseline_accuracy < 1.0:
            probe_quality = (accuracy - baseline_accuracy) / (1 - baseline_accuracy)
            probe_quality = max(0.0, min(1.0, probe_quality))
        else:
            probe_quality = 0.0
        
        logger.info(
            f"Linear probe completed: accuracy={accuracy:.3f}, quality={probe_quality:.3f}",
            extra={
                "attribute_name": attribute_name,
                "accuracy": accuracy,
                "std": std,
                "baseline_accuracy": baseline_accuracy,
                "probe_quality": probe_quality
            }
        )
        
        return ProbeResult(
            attribute_name=attribute_name,
            accuracy=accuracy,
            std=std,
            baseline_accuracy=baseline_accuracy,
            probe_quality=probe_quality
        )
    
    def dimensionality_analysis(
        self,
        activations: Union[np.ndarray, List[List[float]]],
        variance_threshold: float = 0.95
    ) -> DimensionalityResult:
        """
        표현 공간의 차원과 복잡도 분석
        
        PCA로 내재 차원(intrinsic dimensionality)을 측정합니다.
        낮은 내재 차원은 모델이 간결한 표현을 학습했음을 의미할 수 있습니다.
        
        Args:
            activations: (n_samples, n_features) 활성화 데이터
            variance_threshold: 내재 차원 결정을 위한 설명 분산 임계값
            
        Returns:
            DimensionalityResult with dimensionality metrics
        """
        X = self._preprocess_activations(activations)
        n_samples, n_features = X.shape
        
        # PCA 수행
        n_components = min(n_samples, n_features)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pca = PCA(n_components=n_components, random_state=self.random_state)
            pca.fit(X)
        
        # 설명 분산 비율
        explained_variance = pca.explained_variance_ratio_.tolist()
        cumulative_variance = np.cumsum(explained_variance).tolist()
        
        # 내재 차원: variance_threshold 이상을 설명하는 최소 차원
        above_threshold = np.where(np.array(cumulative_variance) >= variance_threshold)[0]
        if len(above_threshold) > 0:
            intrinsic_dim = int(above_threshold[0] + 1)  # +1 because index is 0-based
        else:
            # 임계값을 만족하는 차원이 없으면 전체 차원 사용
            intrinsic_dim = n_components
        
        # 유효 랭크 (엔트로피 기반)
        # Effective rank = exp(H(p)), where H(p) is entropy of explained variance
        p = pca.explained_variance_ratio_
        p = p[p > 0]  # 0인 값 제거
        entropy = -np.sum(p * np.log(p))
        effective_rank = float(np.exp(entropy))
        
        # 차원 효율성 점수: 적은 차원으로 많은 분산을 설명할수록 높음
        # effective_rank가 작을수록, intrinsic_dim이 작을수록 효율적
        # 정규화: 1 - (intrinsic_dim / n_components) * (effective_rank / n_components)
        dim_ratio = intrinsic_dim / n_components
        rank_ratio = min(effective_rank / n_components, 1.0)
        dimensionality_score = 1.0 - (dim_ratio * rank_ratio)
        
        return DimensionalityResult(
            intrinsic_dimension=intrinsic_dim,
            total_dimensions=n_components,
            explained_variance_ratio=explained_variance,
            cumulative_variance=cumulative_variance,
            effective_rank=effective_rank,
            dimensionality_score=dimensionality_score
        )
    
    @log_performance()
    def representation_drift(
        self,
        activations_list: List[np.ndarray],
        reference_idx: int = 0
    ) -> DriftResult:
        """
        여러 입력에 대한 표현의 일관성/변화 추적
        
        시간에 따라 또는 여러 프롬프트 변형에 대해 표현이 얼마나 변하는지 측정합니다.
        높은 drift는 불안정성을 의미할 수 있습니다.
        
        Args:
            activations_list: 여러 활성화 배열의 리스트
            reference_idx: 기준이 되는 활성화의 인덱스
            
        Returns:
            DriftResult with drift metrics
            
        Raises:
            InsufficientDataError: 활성화가 2개 미만일 경우
            DataShapeError: 활성화 형태 불일치 시
        """
        logger.debug(
            f"Starting drift analysis with {len(activations_list)} activation sets",
            extra={"n_sets": len(activations_list), "reference_idx": reference_idx}
        )
        
        if len(activations_list) < 2:
            logger.error(f"Insufficient activation sets: {len(activations_list)}")
            raise InsufficientDataError(
                "Need at least 2 activation sets for drift analysis",
                details={"n_sets": len(activations_list)}
            )
        
        # 모든 활성화를 전처리
        try:
            processed = [self._preprocess_activations(act) for act in activations_list]
        except Exception as e:
            logger.error(f"Failed to preprocess activations: {e}")
            raise
        
        # 모든 활성화가 같은 형태인지 확인
        shapes = [act.shape for act in processed]
        if len(set(shapes)) > 1:
            logger.error(f"Shape mismatch in activation sets: {shapes}")
            raise DataShapeError(
                "All activation sets must have same shape",
                details={"shapes": shapes}
            )
        
        # 기준 활성화
        reference = processed[reference_idx]
        
        # 각 활성화와 기준 간의 거리 계산 (Frobenius norm)
        distances = []
        for i, act in enumerate(processed):
            if i != reference_idx:
                distance = np.linalg.norm(act - reference, ord='fro')
                distances.append(distance)
                logger.debug(f"Distance from reference to set {i}: {distance:.3f}")
        
        distances = np.array(distances)
        
        # 거리의 변화율 계산
        if len(distances) > 1:
            # 시계열적 변화: 연속된 샘플 간 거리 변화의 표준편차
            sequential_diffs = np.diff(distances)
            drift_rate = float(np.std(sequential_diffs)) if len(sequential_diffs) > 0 else 0.0
        else:
            drift_rate = 0.0
        
        mean_dist = float(np.mean(distances))
        std_dist = float(np.std(distances))
        max_dist = float(np.max(distances))
        
        # 일관성 점수: 거리가 작을수록 높음
        if max_dist > 0:
            consistency_score = float(np.exp(-mean_dist / max_dist))
        else:
            consistency_score = 1.0
        
        logger.info(
            f"Drift analysis completed: mean_distance={mean_dist:.3f}, consistency={consistency_score:.3f}",
            extra={
                "mean_distance": mean_dist,
                "std_distance": std_dist,
                "max_distance": max_dist,
                "drift_rate": drift_rate,
                "consistency_score": consistency_score
            }
        )
        
        return DriftResult(
            mean_distance=mean_dist,
            std_distance=std_dist,
            max_distance=max_dist,
            drift_rate=drift_rate,
            consistency_score=consistency_score
        )
    
    @log_performance()
    def comprehensive_analysis(
        self,
        activations: Union[np.ndarray, List[List[float]]],
        labels: Optional[Union[np.ndarray, List[int]]] = None,
        activations_variants: Optional[List[np.ndarray]] = None
    ) -> Dict[str, Any]:
        """
        종합 내부 표현 분석
        
        모든 메트릭을 한 번에 계산하여 전체적인 내부 표현 품질을 평가합니다.
        
        Args:
            activations: (n_samples, n_features) 활성화 데이터
            labels: (optional) 프로브 분석을 위한 레이블
            activations_variants: (optional) drift 분석을 위한 변형 활성화들
            
        Returns:
            모든 메트릭을 포함한 딕셔너리
        """
        logger.info(
            "Starting comprehensive representation analysis",
            extra={
                "has_labels": labels is not None,
                "has_variants": activations_variants is not None
            }
        )
        
        X = self._preprocess_activations(activations)
        results = {}
        
        # 1. Clustering
        try:
            clustering = self.activation_clustering(X)
            results['clustering'] = {
                'n_clusters': clustering.n_clusters,
                'silhouette_score': clustering.silhouette_score,
                'davies_bouldin_score': clustering.davies_bouldin_score,
                'quality_score': clustering.quality_score
            }
            logger.debug("Clustering analysis completed successfully")
        except Exception as e:
            logger.warning(f"Clustering analysis failed: {e}")
            results['clustering'] = {'error': str(e)}
        
        # 2. Linear Probe (레이블이 있을 경우)
        if labels is not None:
            try:
                probe = self.linear_probe(X, labels, attribute_name="target")
                results['probe'] = {
                    'accuracy': probe.accuracy,
                    'std': probe.std,
                    'baseline_accuracy': probe.baseline_accuracy,
                    'probe_quality': probe.probe_quality
                }
                logger.debug("Probe analysis completed successfully")
            except Exception as e:
                logger.warning(f"Probe analysis failed: {e}")
                results['probe'] = {'error': str(e)}
        
        # 3. Dimensionality
        try:
            dim = self.dimensionality_analysis(X)
            results['dimensionality'] = {
                'intrinsic_dimension': dim.intrinsic_dimension,
                'total_dimensions': dim.total_dimensions,
                'effective_rank': dim.effective_rank,
                'dimensionality_score': dim.dimensionality_score
            }
            logger.debug("Dimensionality analysis completed successfully")
        except Exception as e:
            logger.warning(f"Dimensionality analysis failed: {e}")
            results['dimensionality'] = {'error': str(e)}
        
        # 4. Drift (변형 활성화가 있을 경우)
        if activations_variants is not None and len(activations_variants) > 0:
            try:
                # 원본을 첫 번째로 추가
                all_activations = [X] + activations_variants
                drift = self.representation_drift(all_activations)
                results['drift'] = {
                    'mean_distance': drift.mean_distance,
                    'std_distance': drift.std_distance,
                    'max_distance': drift.max_distance,
                    'drift_rate': drift.drift_rate,
                    'consistency_score': drift.consistency_score
                }
                logger.debug("Drift analysis completed successfully")
            except Exception as e:
                logger.warning(f"Drift analysis failed: {e}")
                results['drift'] = {'error': str(e)}
        
        # 종합 점수 계산
        scores = []
        if 'clustering' in results and 'quality_score' in results['clustering']:
            scores.append(results['clustering']['quality_score'])
        if 'probe' in results and 'probe_quality' in results['probe']:
            scores.append(results['probe']['probe_quality'])
        if 'dimensionality' in results and 'dimensionality_score' in results['dimensionality']:
            scores.append(results['dimensionality']['dimensionality_score'])
        if 'drift' in results and 'consistency_score' in results['drift']:
            scores.append(results['drift']['consistency_score'])
        
        if scores:
            results['overall_quality'] = float(np.mean(scores))
        else:
            results['overall_quality'] = 0.0
        
        logger.info(
            f"Comprehensive analysis completed: overall_quality={results['overall_quality']:.3f}",
            extra={
                "overall_quality": results['overall_quality'],
                "metrics_computed": len(scores),
                "has_errors": any('error' in v for v in results.values() if isinstance(v, dict))
            }
        )
        
        return results
