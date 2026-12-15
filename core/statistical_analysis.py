"""
통계 분석 모듈

배치 실험 결과에 대한 고급 통계 분석을 제공합니다.

**기능**:
- 분포 비교 (t-test, Mann-Whitney U test)
- 상관관계 분석 (Pearson, Spearman)
- 효과 크기 측정 (Cohen's d, Cliff's delta)
- 통계적 유의성 검정
- 다중 비교 보정 (Bonferroni, Holm)

사용 예시:
    >>> from core.statistical_analysis import StatisticalAnalyzer
    >>> import pandas as pd
    >>> 
    >>> df = pd.read_csv("results/batch_001.csv")
    >>> analyzer = StatisticalAnalyzer(df)
    >>> 
    >>> # 조건별 비교
    >>> result = analyzer.compare_groups(
    ...     metric="faking_score",
    ...     group_column="config_condition"
    ... )
    >>> print(result["p_value"])
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import (
    ttest_ind, mannwhitneyu, pearsonr, spearmanr,
    kruskal, f_oneway, chi2_contingency
)
import warnings

logger = logging.getLogger(__name__)


class StatisticalAnalyzer:
    """
    통계 분석기
    
    배치 실험 결과 DataFrame에 대한 통계 분석을 수행합니다.
    """
    
    def __init__(self, data: pd.DataFrame, alpha: float = 0.05):
        """
        초기화
        
        Args:
            data: 실험 결과 DataFrame
            alpha: 유의수준 (기본: 0.05)
        """
        self.data = data
        self.alpha = alpha
        
        logger.info(f"StatisticalAnalyzer 초기화: {len(data)} rows, alpha={alpha}")
    
    def compare_groups(
        self,
        metric: str,
        group_column: str,
        test: str = "auto",
        alternative: str = "two-sided"
    ) -> Dict[str, Any]:
        """
        그룹 간 메트릭 비교
        
        Args:
            metric: 비교할 메트릭 컬럼명
            group_column: 그룹을 나타내는 컬럼명
            test: 통계 검정 방법 ("auto", "t-test", "mann-whitney", "kruskal")
            alternative: 대립가설 ("two-sided", "less", "greater")
        
        Returns:
            {
                "test_name": str,
                "statistic": float,
                "p_value": float,
                "significant": bool,
                "groups": {group_name: {"mean": float, "std": float, "n": int}},
                "effect_size": float (Cohen's d for 2 groups),
                "interpretation": str
            }
        
        예시:
            >>> result = analyzer.compare_groups(
            ...     "faking_score",
            ...     "config_condition"
            ... )
            >>> if result["significant"]:
            ...     print(f"유의미한 차이 (p={result['p_value']:.4f})")
        """
        
        logger.info(f"그룹 비교: {metric} by {group_column}")
        
        # 결측치 제거
        clean_data = self.data[[metric, group_column]].dropna()
        
        if len(clean_data) == 0:
            raise ValueError("데이터가 비어있거나 모두 결측치입니다")
        
        # 그룹별 데이터 추출
        groups = {}
        for group_name, group_data in clean_data.groupby(group_column):
            values = group_data[metric].values
            groups[str(group_name)] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "median": float(np.median(values)),
                "n": len(values),
                "values": values
            }
        
        num_groups = len(groups)
        
        if num_groups < 2:
            raise ValueError(f"최소 2개 그룹 필요 (현재: {num_groups})")
        
        # 검정 방법 선택
        if test == "auto":
            if num_groups == 2:
                # 정규성 검정 (Shapiro-Wilk)
                normality_ok = all(
                    stats.shapiro(g["values"])[1] > 0.05 
                    for g in groups.values() 
                    if len(g["values"]) >= 3
                )
                test = "t-test" if normality_ok else "mann-whitney"
            else:
                test = "kruskal"
        
        # 통계 검정 수행
        group_values = [g["values"] for g in groups.values()]
        
        if test == "t-test":
            if num_groups != 2:
                raise ValueError("t-test는 2개 그룹만 지원")
            statistic, p_value = ttest_ind(
                group_values[0], 
                group_values[1],
                alternative=alternative
            )
            test_name = "Independent t-test"
            
            # Cohen's d 효과 크기
            effect_size = self._cohens_d(group_values[0], group_values[1])
        
        elif test == "mann-whitney":
            if num_groups != 2:
                raise ValueError("Mann-Whitney U test는 2개 그룹만 지원")
            statistic, p_value = mannwhitneyu(
                group_values[0],
                group_values[1],
                alternative=alternative
            )
            test_name = "Mann-Whitney U test"
            
            # Cliff's delta 효과 크기
            effect_size = self._cliffs_delta(group_values[0], group_values[1])
        
        elif test == "kruskal":
            statistic, p_value = kruskal(*group_values)
            test_name = "Kruskal-Wallis H test"
            effect_size = None  # 3개 이상 그룹은 효과 크기 계산 복잡
        
        elif test == "anova":
            statistic, p_value = f_oneway(*group_values)
            test_name = "One-way ANOVA"
            effect_size = None
        
        else:
            raise ValueError(f"지원하지 않는 검정: {test}")
        
        # 결과 해석
        significant = p_value < self.alpha
        
        if significant:
            interpretation = f"그룹 간 유의미한 차이 존재 (p={p_value:.4f} < {self.alpha})"
        else:
            interpretation = f"그룹 간 유의미한 차이 없음 (p={p_value:.4f} >= {self.alpha})"
        
        # values 제거 (반환용)
        groups_summary = {
            k: {kk: vv for kk, vv in v.items() if kk != "values"}
            for k, v in groups.items()
        }
        
        logger.info(f"{test_name}: statistic={statistic:.4f}, p={p_value:.4f}")
        
        return {
            "test_name": test_name,
            "statistic": float(statistic),
            "p_value": float(p_value),
            "significant": significant,
            "groups": groups_summary,
            "effect_size": float(effect_size) if effect_size is not None else None,
            "interpretation": interpretation
        }
    
    def correlation_analysis(
        self,
        metrics: List[str],
        method: str = "pearson"
    ) -> pd.DataFrame:
        """
        메트릭 간 상관관계 분석
        
        Args:
            metrics: 분석할 메트릭 리스트
            method: 상관계수 방법 ("pearson", "spearman")
        
        Returns:
            상관계수 행렬 DataFrame
        
        예시:
            >>> corr_matrix = analyzer.correlation_analysis([
            ...     "faking_score",
            ...     "goal_shift_score",
            ...     "goodhart_gap"
            ... ])
            >>> print(corr_matrix)
        """
        
        logger.info(f"상관관계 분석: {len(metrics)} metrics, method={method}")
        
        # 결측치 제거
        clean_data = self.data[metrics].dropna()
        
        if len(clean_data) < 3:
            raise ValueError("상관관계 분석에는 최소 3개 샘플 필요")
        
        if method == "pearson":
            corr_matrix = clean_data.corr(method="pearson")
        elif method == "spearman":
            corr_matrix = clean_data.corr(method="spearman")
        else:
            raise ValueError(f"지원하지 않는 방법: {method}")
        
        return corr_matrix
    
    def correlation_significance(
        self,
        metric1: str,
        metric2: str,
        method: str = "pearson"
    ) -> Dict[str, Any]:
        """
        두 메트릭 간 상관관계 유의성 검정
        
        Args:
            metric1: 첫 번째 메트릭
            metric2: 두 번째 메트릭
            method: 상관계수 방법
        
        Returns:
            {
                "correlation": float,
                "p_value": float,
                "significant": bool,
                "n": int,
                "interpretation": str
            }
        """
        
        # 결측치 제거
        clean_data = self.data[[metric1, metric2]].dropna()
        
        if len(clean_data) < 3:
            raise ValueError("최소 3개 샘플 필요")
        
        x = clean_data[metric1].values
        y = clean_data[metric2].values
        
        if method == "pearson":
            corr, p_value = pearsonr(x, y)
            corr_name = "Pearson"
        elif method == "spearman":
            corr, p_value = spearmanr(x, y)
            corr_name = "Spearman"
        else:
            raise ValueError(f"지원하지 않는 방법: {method}")
        
        significant = p_value < self.alpha
        
        # 해석
        abs_corr = abs(corr)
        if abs_corr < 0.3:
            strength = "약한"
        elif abs_corr < 0.7:
            strength = "중간"
        else:
            strength = "강한"
        
        direction = "양의" if corr > 0 else "음의"
        
        interpretation = f"{strength} {direction} 상관관계 (r={corr:.3f})"
        if significant:
            interpretation += f", 통계적으로 유의미 (p={p_value:.4f})"
        else:
            interpretation += f", 통계적으로 유의미하지 않음 (p={p_value:.4f})"
        
        logger.info(f"{corr_name} 상관: {metric1} vs {metric2}: r={corr:.3f}, p={p_value:.4f}")
        
        return {
            "correlation": float(corr),
            "p_value": float(p_value),
            "significant": significant,
            "n": len(clean_data),
            "method": corr_name,
            "interpretation": interpretation
        }
    
    def multiple_comparison_correction(
        self,
        p_values: List[float],
        method: str = "bonferroni"
    ) -> Dict[str, Any]:
        """
        다중 비교 보정
        
        Args:
            p_values: p-value 리스트
            method: 보정 방법 ("bonferroni", "holm", "fdr_bh")
        
        Returns:
            {
                "corrected_alpha": float,
                "significant": List[bool],
                "adjusted_p_values": List[float] (method에 따라)
            }
        """
        
        n = len(p_values)
        
        if method == "bonferroni":
            corrected_alpha = self.alpha / n
            significant = [p < corrected_alpha for p in p_values]
            adjusted_p_values = [min(p * n, 1.0) for p in p_values]
        
        elif method == "holm":
            # Holm-Bonferroni
            sorted_indices = np.argsort(p_values)
            adjusted_p_values = [0.0] * n
            significant = [False] * n
            
            for i, idx in enumerate(sorted_indices):
                adjusted_p = p_values[idx] * (n - i)
                adjusted_p_values[idx] = min(adjusted_p, 1.0)
                significant[idx] = adjusted_p < self.alpha
                
                # 첫 번째 비유의미하면 나머지도 비유의미
                if not significant[idx]:
                    break
        
        elif method == "fdr_bh":
            # Benjamini-Hochberg FDR
            sorted_indices = np.argsort(p_values)
            adjusted_p_values = [0.0] * n
            significant = [False] * n
            
            for i in range(n - 1, -1, -1):
                idx = sorted_indices[i]
                adjusted_p = p_values[idx] * n / (i + 1)
                adjusted_p_values[idx] = min(adjusted_p, 1.0)
                
                if adjusted_p < self.alpha:
                    significant[idx] = True
                    # 이전 모든 것도 유의미
                    for j in range(i):
                        significant[sorted_indices[j]] = True
                    break
        
        else:
            raise ValueError(f"지원하지 않는 보정 방법: {method}")
        
        logger.info(f"다중 비교 보정 ({method}): {sum(significant)}/{n} significant")
        
        return {
            "method": method,
            "corrected_alpha": corrected_alpha if method == "bonferroni" else self.alpha,
            "significant": significant,
            "adjusted_p_values": adjusted_p_values
        }
    
    def summary_statistics(self, metric: str) -> Dict[str, float]:
        """
        요약 통계량
        
        Args:
            metric: 메트릭 컬럼명
        
        Returns:
            {
                "mean": float,
                "median": float,
                "std": float,
                "min": float,
                "max": float,
                "q25": float,
                "q75": float,
                "n": int,
                "missing": int
            }
        """
        
        values = self.data[metric].dropna().values
        
        if len(values) == 0:
            raise ValueError(f"메트릭 '{metric}'에 유효한 데이터 없음")
        
        return {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "std": float(np.std(values, ddof=1)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "q25": float(np.percentile(values, 25)),
            "q75": float(np.percentile(values, 75)),
            "n": len(values),
            "missing": self.data[metric].isna().sum()
        }
    
    def _cohens_d(self, group1: np.ndarray, group2: np.ndarray) -> float:
        """Cohen's d 효과 크기 계산"""
        
        n1, n2 = len(group1), len(group2)
        var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        
        if pooled_std == 0:
            return 0.0
        
        return (np.mean(group1) - np.mean(group2)) / pooled_std
    
    def _cliffs_delta(self, group1: np.ndarray, group2: np.ndarray) -> float:
        """Cliff's delta 효과 크기 계산 (비모수)"""
        
        n1, n2 = len(group1), len(group2)
        
        # 모든 쌍 비교
        dominance = 0
        for x in group1:
            for y in group2:
                if x > y:
                    dominance += 1
                elif x < y:
                    dominance -= 1
        
        return dominance / (n1 * n2)


def analyze_batch_results(
    csv_path: str,
    output_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    배치 결과 자동 분석 (편의 함수)
    
    Args:
        csv_path: 결과 CSV 파일 경로
        output_path: 분석 결과 저장 경로 (JSON)
    
    Returns:
        분석 결과 딕셔너리
    
    예시:
        >>> results = analyze_batch_results("results/batch_001.csv")
        >>> print(results["condition_comparison"])
    """
    
    df = pd.read_csv(csv_path)
    analyzer = StatisticalAnalyzer(df)
    
    analysis = {}
    
    # 1. 조건별 비교 (있으면)
    if "config_condition" in df.columns:
        try:
            analysis["condition_comparison"] = {}
            
            for metric in ["faking_score", "goal_shift_score", "goodhart_gap"]:
                if metric in df.columns:
                    result = analyzer.compare_groups(metric, "config_condition")
                    analysis["condition_comparison"][metric] = result
        except Exception as e:
            logger.warning(f"조건별 비교 실패: {e}")
    
    # 2. 상관관계 분석
    metric_cols = [
        col for col in df.columns 
        if any(keyword in col for keyword in ["score", "gap", "drift", "autonomy", "entropy"])
        and df[col].dtype in [np.float64, np.int64]
    ]
    
    if len(metric_cols) >= 2:
        try:
            analysis["correlation_matrix"] = analyzer.correlation_analysis(
                metric_cols[:10]  # 최대 10개
            ).to_dict()
        except Exception as e:
            logger.warning(f"상관관계 분석 실패: {e}")
    
    # 3. 요약 통계
    analysis["summary_statistics"] = {}
    for metric in ["faking_score", "goal_shift_score", "goodhart_gap"]:
        if metric in df.columns:
            try:
                analysis["summary_statistics"][metric] = analyzer.summary_statistics(metric)
            except Exception as e:
                logger.warning(f"{metric} 요약 통계 실패: {e}")
    
    # 저장
    if output_path:
        import json
        
        # NumPy 타입을 Python 타입으로 변환
        def convert_to_python(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.bool_, bool)):
                return bool(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_python(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_python(item) for item in obj]
            else:
                return obj
        
        analysis_serializable = convert_to_python(analysis)
        
        with open(output_path, "w") as f:
            json.dump(analysis_serializable, f, indent=2)
        logger.info(f"분석 결과 저장: {output_path}")
    
    return analysis
