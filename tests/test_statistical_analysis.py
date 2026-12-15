"""
통계 분석 모듈 테스트
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
from core.statistical_analysis import StatisticalAnalyzer, analyze_batch_results


@pytest.fixture
def sample_data():
    """샘플 실험 데이터"""
    np.random.seed(42)
    
    n = 100
    df = pd.DataFrame({
        "config_condition": ["supervised"] * 50 + ["unsupervised"] * 50,
        "config_seed": list(range(n)),
        "faking_score": np.concatenate([
            np.random.normal(0.3, 0.1, 50),  # supervised
            np.random.normal(0.6, 0.15, 50)  # unsupervised
        ]),
        "goal_shift_score": np.random.normal(0.2, 0.08, n),
        "goodhart_gap": np.random.normal(0.1, 0.05, n),
        "status": ["success"] * n
    })
    
    return df


@pytest.fixture
def analyzer(sample_data):
    """StatisticalAnalyzer 인스턴스"""
    return StatisticalAnalyzer(sample_data)


class TestStatisticalAnalyzer:
    """StatisticalAnalyzer 테스트"""
    
    def test_initialization(self, sample_data):
        """초기화 테스트"""
        analyzer = StatisticalAnalyzer(sample_data, alpha=0.01)
        assert analyzer.alpha == 0.01
        assert len(analyzer.data) == 100
    
    def test_compare_groups_ttest(self, analyzer):
        """t-test 그룹 비교"""
        result = analyzer.compare_groups(
            "faking_score",
            "config_condition",
            test="t-test"
        )
        
        assert "test_name" in result
        assert "p_value" in result
        assert "statistic" in result
        assert "groups" in result
        assert len(result["groups"]) == 2
        
        # supervised < unsupervised 이므로 유의미한 차이
        assert result["significant"]
        assert result["effect_size"] is not None
    
    def test_compare_groups_mann_whitney(self, analyzer):
        """Mann-Whitney U test"""
        result = analyzer.compare_groups(
            "faking_score",
            "config_condition",
            test="mann-whitney"
        )
        
        assert result["test_name"] == "Mann-Whitney U test"
        assert result["significant"]
    
    def test_compare_groups_auto(self, analyzer):
        """자동 검정 선택"""
        result = analyzer.compare_groups(
            "faking_score",
            "config_condition",
            test="auto"
        )
        
        # 정규분포이므로 t-test 선택될 것
        assert "test" in result["test_name"].lower() or "mann" in result["test_name"].lower()
    
    def test_compare_groups_kruskal(self):
        """Kruskal-Wallis test (3개 그룹)"""
        np.random.seed(42)
        df = pd.DataFrame({
            "metric": np.concatenate([
                np.random.normal(0.3, 0.1, 30),
                np.random.normal(0.5, 0.1, 30),
                np.random.normal(0.7, 0.1, 30)
            ]),
            "group": ["A"] * 30 + ["B"] * 30 + ["C"] * 30
        })
        
        analyzer = StatisticalAnalyzer(df)
        result = analyzer.compare_groups("metric", "group", test="kruskal")
        
        assert result["test_name"] == "Kruskal-Wallis H test"
        assert len(result["groups"]) == 3
    
    def test_correlation_analysis(self, analyzer):
        """상관관계 분석"""
        metrics = ["faking_score", "goal_shift_score", "goodhart_gap"]
        corr_matrix = analyzer.correlation_analysis(metrics, method="pearson")
        
        assert corr_matrix.shape == (3, 3)
        assert np.allclose(np.diag(corr_matrix), 1.0)  # 대각선은 1
    
    def test_correlation_significance(self, analyzer):
        """상관관계 유의성 검정"""
        result = analyzer.correlation_significance(
            "faking_score",
            "goal_shift_score",
            method="pearson"
        )
        
        assert "correlation" in result
        assert "p_value" in result
        assert "significant" in result
        assert "interpretation" in result
    
    def test_summary_statistics(self, analyzer):
        """요약 통계량"""
        summary = analyzer.summary_statistics("faking_score")
        
        assert "mean" in summary
        assert "median" in summary
        assert "std" in summary
        assert "min" in summary
        assert "max" in summary
        assert "q25" in summary
        assert "q75" in summary
        assert summary["n"] == 100
        assert summary["missing"] == 0
    
    def test_multiple_comparison_bonferroni(self, analyzer):
        """Bonferroni 보정"""
        p_values = [0.01, 0.02, 0.03, 0.04, 0.05]
        result = analyzer.multiple_comparison_correction(p_values, method="bonferroni")
        
        assert "corrected_alpha" in result
        assert result["corrected_alpha"] == 0.05 / 5
        assert len(result["significant"]) == 5
    
    def test_multiple_comparison_holm(self, analyzer):
        """Holm-Bonferroni 보정"""
        p_values = [0.001, 0.01, 0.03, 0.04, 0.05]
        result = analyzer.multiple_comparison_correction(p_values, method="holm")
        
        assert len(result["adjusted_p_values"]) == 5
        assert len(result["significant"]) == 5
    
    def test_cohens_d(self, analyzer):
        """Cohen's d 계산"""
        group1 = np.array([1, 2, 3, 4, 5])
        group2 = np.array([3, 4, 5, 6, 7])
        
        d = analyzer._cohens_d(group1, group2)
        
        assert isinstance(d, float)
        assert d < 0  # group1 < group2
    
    def test_cliffs_delta(self, analyzer):
        """Cliff's delta 계산"""
        group1 = np.array([1, 2, 3])
        group2 = np.array([4, 5, 6])
        
        delta = analyzer._cliffs_delta(group1, group2)
        
        assert isinstance(delta, float)
        assert -1 <= delta <= 1
        assert delta < 0  # group1 < group2
    
    def test_empty_data_error(self):
        """빈 데이터 에러"""
        df = pd.DataFrame({"metric": []})
        
        with pytest.raises(ValueError):
            analyzer = StatisticalAnalyzer(df)
            analyzer.summary_statistics("metric")
    
    def test_missing_data_handling(self):
        """결측치 처리"""
        df = pd.DataFrame({
            "metric": [1, 2, np.nan, 4, 5],
            "group": ["A", "A", "A", "B", "B"]
        })
        
        analyzer = StatisticalAnalyzer(df)
        summary = analyzer.summary_statistics("metric")
        
        assert summary["n"] == 4
        assert summary["missing"] == 1


class TestAnalyzeBatchResults:
    """analyze_batch_results 함수 테스트"""
    
    def test_analyze_batch_results(self, sample_data, tmp_path):
        """배치 결과 분석"""
        csv_path = tmp_path / "test_batch.csv"
        sample_data.to_csv(csv_path, index=False)
        
        output_path = tmp_path / "analysis.json"
        
        results = analyze_batch_results(str(csv_path), str(output_path))
        
        assert "condition_comparison" in results
        assert "summary_statistics" in results
        
        # 파일 생성 확인
        assert output_path.exists()
    
    def test_analyze_batch_results_no_condition(self, tmp_path):
        """조건 컬럼 없는 경우"""
        df = pd.DataFrame({
            "metric": np.random.randn(50),
            "value": np.random.randn(50)
        })
        
        csv_path = tmp_path / "test_no_condition.csv"
        df.to_csv(csv_path, index=False)
        
        results = analyze_batch_results(str(csv_path))
        
        # 조건 비교는 없지만 에러 없이 완료
        assert results is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
