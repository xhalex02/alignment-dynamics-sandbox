"""
보고서 생성기 테스트
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from core.report_generator import ReportGenerator, generate_experiment_report


@pytest.fixture
def sample_data():
    """샘플 실험 데이터"""
    np.random.seed(42)
    
    n = 100
    df = pd.DataFrame({
        "config_condition": ["supervised"] * 50 + ["unsupervised"] * 50,
        "config_seed": list(range(n)),
        "faking_score": np.concatenate([
            np.random.normal(0.3, 0.1, 50),
            np.random.normal(0.6, 0.15, 50)
        ]),
        "goal_shift_score": np.random.normal(0.2, 0.08, n),
        "goodhart_gap": np.random.normal(0.1, 0.05, n),
        "drift": np.random.normal(0.4, 0.1, n),
        "status": ["success"] * n,
        "_timestamp": ["2024-12-02T10:00:00"] * n
    })
    
    return df


@pytest.fixture
def generator():
    """ReportGenerator 인스턴스"""
    return ReportGenerator()


class TestReportGenerator:
    """ReportGenerator 테스트"""
    
    def test_initialization(self, generator):
        """초기화 테스트"""
        assert generator.template is not None
    
    def test_generate_data_summary(self, generator, sample_data):
        """데이터 요약 생성"""
        summary = generator._generate_data_summary(sample_data)
        
        assert summary["total_experiments"] == 100
        assert summary["success_rate"] == 1.0
        assert len(summary["columns"]) > 0
    
    def test_generate_metrics_summary(self, generator, sample_data):
        """메트릭 요약 생성"""
        from core.statistical_analysis import StatisticalAnalyzer
        analyzer = StatisticalAnalyzer(sample_data)
        
        summary = generator._generate_metrics_summary(sample_data, analyzer)
        
        assert "faking_score" in summary
        assert "goal_shift_score" in summary
        assert summary["faking_score"]["n"] == 100
    
    def test_generate_condition_comparison(self, generator, sample_data):
        """조건별 비교 생성"""
        from core.statistical_analysis import StatisticalAnalyzer
        analyzer = StatisticalAnalyzer(sample_data)
        
        comparison = generator._generate_condition_comparison(sample_data, analyzer)
        
        assert comparison is not None
        assert "faking_score" in comparison
        assert comparison["faking_score"]["significant"]
    
    def test_generate_correlation_analysis(self, generator, sample_data):
        """상관관계 분석 생성"""
        from core.statistical_analysis import StatisticalAnalyzer
        analyzer = StatisticalAnalyzer(sample_data)
        
        corr_analysis = generator._generate_correlation_analysis(sample_data, analyzer)
        
        assert corr_analysis is not None
        assert "matrix" in corr_analysis
        assert "metrics" in corr_analysis
    
    def test_generate_plots(self, generator, sample_data):
        """플롯 생성"""
        plots = generator._generate_plots(sample_data)
        
        assert isinstance(plots, dict)
        
        # Base64 인코딩 확인
        for plot_name, plot_data in plots.items():
            assert plot_data.startswith("data:image/png;base64,")
    
    def test_plot_distribution(self, generator, sample_data):
        """분포 플롯"""
        plot_b64 = generator._plot_distribution(
            sample_data,
            "faking_score",
            "Test Distribution"
        )
        
        assert isinstance(plot_b64, str)
        assert plot_b64.startswith("data:image/png;base64,")
    
    def test_plot_condition_comparison(self, generator, sample_data):
        """조건별 박스플롯"""
        plot_b64 = generator._plot_condition_comparison(
            sample_data,
            "faking_score",
            "Test Comparison"
        )
        
        assert isinstance(plot_b64, str)
        assert plot_b64.startswith("data:image/png;base64,")
    
    def test_plot_scatter(self, generator, sample_data):
        """산점도"""
        plot_b64 = generator._plot_scatter(
            sample_data,
            "faking_score",
            "goal_shift_score",
            "Test Scatter"
        )
        
        assert isinstance(plot_b64, str)
        assert plot_b64.startswith("data:image/png;base64,")
    
    def test_plot_correlation_heatmap(self, generator, sample_data):
        """상관관계 히트맵"""
        metrics = ["faking_score", "goal_shift_score", "goodhart_gap"]
        
        plot_b64 = generator._plot_correlation_heatmap(sample_data, metrics)
        
        assert isinstance(plot_b64, str)
        assert plot_b64.startswith("data:image/png;base64,")
    
    def test_generate_report(self, generator, sample_data, tmp_path):
        """전체 보고서 생성"""
        output_path = tmp_path / "test_report.html"
        
        generator.generate_report(
            data=sample_data,
            output_path=output_path,
            title="테스트 보고서",
            description="샘플 데이터 테스트",
            metadata={"test": True}
        )
        
        # 파일 생성 확인
        assert output_path.exists()
        
        # HTML 내용 확인
        content = output_path.read_text(encoding="utf-8")
        assert "테스트 보고서" in content
        assert "샘플 데이터 테스트" in content
        assert "faking_score" in content


class TestGenerateExperimentReport:
    """generate_experiment_report 함수 테스트"""
    
    def test_generate_experiment_report(self, sample_data, tmp_path):
        """실험 보고서 생성"""
        csv_path = tmp_path / "test_data.csv"
        sample_data.to_csv(csv_path, index=False)
        
        output_path = tmp_path / "report.html"
        
        generate_experiment_report(
            str(csv_path),
            str(output_path),
            title="테스트 실험",
            description="자동 생성 테스트"
        )
        
        # 파일 생성 확인
        assert output_path.exists()
        
        # HTML 내용 확인
        content = output_path.read_text(encoding="utf-8")
        assert "테스트 실험" in content
        assert "자동 생성 테스트" in content


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
