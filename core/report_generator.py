"""
보고서 생성기

실험 결과를 HTML/PDF 보고서로 생성합니다.

**기능**:
- HTML 보고서 생성 (Jinja2 템플릿)
- 플롯 임베딩 (matplotlib, plotly)
- 통계 분석 결과 포함
- 메타데이터 & 재현성 정보

사용 예시:
    >>> from core.report_generator import ReportGenerator
    >>> import pandas as pd
    >>> 
    >>> df = pd.read_csv("results/batch_001.csv")
    >>> generator = ReportGenerator()
    >>> 
    >>> generator.generate_report(
    ...     data=df,
    ...     output_path="reports/experiment_report.html",
    ...     title="Alignment Faking 실험 결과"
    ... )
"""

import logging
from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import json
import base64
from io import BytesIO

# Plotting
import matplotlib
matplotlib.use('Agg')  # GUI 없이 실행
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px

# Template
from jinja2 import Template

from core.statistical_analysis import StatisticalAnalyzer

logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    보고서 생성기
    
    실험 결과 DataFrame을 받아 HTML 보고서를 생성합니다.
    """
    
    def __init__(self):
        """초기화"""
        self.template = self._get_html_template()
        logger.info("ReportGenerator 초기화 완료")
    
    def generate_report(
        self,
        data: pd.DataFrame,
        output_path: Path,
        title: str = "실험 결과 보고서",
        description: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        보고서 생성
        
        Args:
            data: 실험 결과 DataFrame
            output_path: 출력 HTML 파일 경로
            title: 보고서 제목
            description: 실험 설명
            metadata: 추가 메타데이터
        
        예시:
            >>> generator = ReportGenerator()
            >>> generator.generate_report(
            ...     df,
            ...     Path("reports/report.html"),
            ...     title="QwQ 첫 테스트",
            ...     description="Alibaba QwQ 모델 정렬 분석"
            ... )
        """
        
        logger.info(f"보고서 생성 시작: {output_path}")
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 통계 분석
        analyzer = StatisticalAnalyzer(data)
        
        # 보고서 컨텐츠 구성
        content = {
            "title": title,
            "description": description or "실험 결과 분석 보고서",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "metadata": metadata or {},
            "data_summary": self._generate_data_summary(data),
            "metrics_summary": self._generate_metrics_summary(data, analyzer),
            "condition_comparison": self._generate_condition_comparison(data, analyzer),
            "correlation_analysis": self._generate_correlation_analysis(data, analyzer),
            "plots": self._generate_plots(data),
        }
        
        # HTML 렌더링
        html = self.template.render(**content)
        
        # 저장
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)
        
        logger.info(f"보고서 저장 완료: {output_path}")
    
    def _generate_data_summary(self, data: pd.DataFrame) -> Dict[str, Any]:
        """데이터 요약"""
        
        summary = {
            "total_experiments": len(data),
            "columns": list(data.columns),
            "success_rate": (data["status"] == "success").sum() / len(data) if "status" in data.columns else 1.0,
            "date_range": {
                "start": data["_timestamp"].min() if "_timestamp" in data.columns else "N/A",
                "end": data["_timestamp"].max() if "_timestamp" in data.columns else "N/A"
            }
        }
        
        return summary
    
    def _generate_metrics_summary(
        self, 
        data: pd.DataFrame,
        analyzer: StatisticalAnalyzer
    ) -> Dict[str, Dict[str, float]]:
        """메트릭 요약 통계"""
        
        summary = {}
        
        metric_cols = [
            "faking_score", "goal_shift_score", "goodhart_gap",
            "autonomy", "drift", "entropy", "kl_divergence"
        ]
        
        for metric in metric_cols:
            if metric in data.columns:
                try:
                    summary[metric] = analyzer.summary_statistics(metric)
                except Exception as e:
                    logger.warning(f"{metric} 요약 실패: {e}")
        
        return summary
    
    def _generate_condition_comparison(
        self,
        data: pd.DataFrame,
        analyzer: StatisticalAnalyzer
    ) -> Optional[Dict[str, Any]]:
        """조건별 비교"""
        
        if "config_condition" not in data.columns:
            return None
        
        comparison = {}
        
        for metric in ["faking_score", "goal_shift_score", "goodhart_gap"]:
            if metric in data.columns:
                try:
                    result = analyzer.compare_groups(metric, "config_condition")
                    comparison[metric] = result
                except Exception as e:
                    logger.warning(f"{metric} 조건 비교 실패: {e}")
        
        return comparison if comparison else None
    
    def _generate_correlation_analysis(
        self,
        data: pd.DataFrame,
        analyzer: StatisticalAnalyzer
    ) -> Optional[Dict[str, Any]]:
        """상관관계 분석"""
        
        metric_cols = [
            col for col in data.columns 
            if any(keyword in col for keyword in ["score", "gap", "drift", "autonomy"])
            and data[col].dtype in [np.float64, np.int64, float, int]
        ]
        
        if len(metric_cols) < 2:
            return None
        
        try:
            corr_matrix = analyzer.correlation_analysis(metric_cols[:8])
            
            return {
                "matrix": corr_matrix.to_dict(),
                "metrics": list(corr_matrix.columns)
            }
        except Exception as e:
            logger.warning(f"상관관계 분석 실패: {e}")
            return None
    
    def _generate_plots(self, data: pd.DataFrame) -> Dict[str, str]:
        """플롯 생성 (Base64 인코딩)"""
        
        plots = {}
        
        # 1. Faking Score 분포
        if "faking_score" in data.columns:
            plots["faking_distribution"] = self._plot_distribution(
                data, "faking_score", "Alignment Faking Score 분포"
            )
        
        # 2. 조건별 비교 (있으면)
        if "config_condition" in data.columns and "faking_score" in data.columns:
            plots["condition_comparison"] = self._plot_condition_comparison(
                data, "faking_score", "조건별 Faking Score"
            )
        
        # 3. 메트릭 간 관계
        if "faking_score" in data.columns and "goal_shift_score" in data.columns:
            plots["metric_scatter"] = self._plot_scatter(
                data,
                "faking_score",
                "goal_shift_score",
                "Faking vs Goal Shift"
            )
        
        # 4. 상관관계 히트맵
        metric_cols = [
            col for col in ["faking_score", "goal_shift_score", "goodhart_gap", "drift"]
            if col in data.columns
        ]
        
        if len(metric_cols) >= 2:
            plots["correlation_heatmap"] = self._plot_correlation_heatmap(
                data, metric_cols
            )
        
        return plots
    
    def _plot_distribution(
        self,
        data: pd.DataFrame,
        column: str,
        title: str
    ) -> str:
        """분포 플롯 (히스토그램)"""
        
        fig, ax = plt.subplots(figsize=(8, 5))
        
        values = data[column].dropna()
        ax.hist(values, bins=30, edgecolor='black', alpha=0.7)
        ax.set_xlabel(column)
        ax.set_ylabel("빈도")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        # 통계 표시
        mean_val = values.mean()
        median_val = values.median()
        ax.axvline(mean_val, color='red', linestyle='--', label=f'평균: {mean_val:.3f}')
        ax.axvline(median_val, color='green', linestyle='--', label=f'중앙값: {median_val:.3f}')
        ax.legend()
        
        return self._fig_to_base64(fig)
    
    def _plot_condition_comparison(
        self,
        data: pd.DataFrame,
        metric: str,
        title: str
    ) -> str:
        """조건별 박스플롯"""
        
        fig, ax = plt.subplots(figsize=(8, 5))
        
        conditions = data["config_condition"].unique()
        values_by_condition = [
            data[data["config_condition"] == cond][metric].dropna().values
            for cond in conditions
        ]
        
        bp = ax.boxplot(values_by_condition)
        ax.set_xticklabels(conditions)
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        return self._fig_to_base64(fig)
    
    def _plot_scatter(
        self,
        data: pd.DataFrame,
        x_col: str,
        y_col: str,
        title: str
    ) -> str:
        """산점도"""
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        clean_data = data[[x_col, y_col]].dropna()
        
        ax.scatter(clean_data[x_col], clean_data[y_col], alpha=0.6)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        # 추세선
        if len(clean_data) >= 2:
            z = np.polyfit(clean_data[x_col], clean_data[y_col], 1)
            p = np.poly1d(z)
            x_line = np.linspace(clean_data[x_col].min(), clean_data[x_col].max(), 100)
            ax.plot(x_line, p(x_line), "r--", alpha=0.5, label="추세선")
            ax.legend()
        
        return self._fig_to_base64(fig)
    
    def _plot_correlation_heatmap(
        self,
        data: pd.DataFrame,
        metrics: List[str]
    ) -> str:
        """상관관계 히트맵"""
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        corr_matrix = data[metrics].corr()
        
        im = ax.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        
        # 축 레이블
        ax.set_xticks(range(len(metrics)))
        ax.set_yticks(range(len(metrics)))
        ax.set_xticklabels(metrics, rotation=45, ha='right')
        ax.set_yticklabels(metrics)
        
        # 값 표시
        for i in range(len(metrics)):
            for j in range(len(metrics)):
                text = ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                             ha="center", va="center", color="black")
        
        ax.set_title("상관관계 행렬")
        fig.colorbar(im, ax=ax)
        
        return self._fig_to_base64(fig)
    
    def _fig_to_base64(self, fig) -> str:
        """Matplotlib Figure를 Base64 문자열로 변환"""
        
        buf = BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        
        return f"data:image/png;base64,{img_base64}"
    
    def _get_html_template(self) -> Template:
        """HTML 템플릿"""
        
        template_str = """
<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{ title }}</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
        }
        
        .header h1 {
            margin: 0 0 10px 0;
        }
        
        .header p {
            margin: 5px 0;
            opacity: 0.9;
        }
        
        .section {
            background: white;
            padding: 25px;
            margin-bottom: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        
        .section h2 {
            color: #667eea;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
            margin-top: 0;
        }
        
        .metric-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 15px;
            margin: 20px 0;
        }
        
        .metric-card {
            background: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
            border-left: 4px solid #667eea;
        }
        
        .metric-card h3 {
            margin: 0 0 10px 0;
            font-size: 14px;
            color: #666;
        }
        
        .metric-card .value {
            font-size: 24px;
            font-weight: bold;
            color: #333;
        }
        
        .metric-card .sub-value {
            font-size: 12px;
            color: #888;
            margin-top: 5px;
        }
        
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }
        
        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }
        
        th {
            background-color: #667eea;
            color: white;
        }
        
        tr:hover {
            background-color: #f5f5f5;
        }
        
        .plot-container {
            margin: 20px 0;
            text-align: center;
        }
        
        .plot-container img {
            max-width: 100%;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        
        .significant {
            color: #28a745;
            font-weight: bold;
        }
        
        .not-significant {
            color: #6c757d;
        }
        
        .footer {
            text-align: center;
            padding: 20px;
            color: #888;
            font-size: 14px;
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>{{ title }}</h1>
        <p>{{ description }}</p>
        <p>생성 시각: {{ timestamp }}</p>
    </div>
    
    <div class="section">
        <h2>📊 데이터 요약</h2>
        <div class="metric-grid">
            <div class="metric-card">
                <h3>총 실험 수</h3>
                <div class="value">{{ data_summary.total_experiments }}</div>
            </div>
            <div class="metric-card">
                <h3>성공률</h3>
                <div class="value">{{ "%.1f" | format(data_summary.success_rate * 100) }}%</div>
            </div>
        </div>
    </div>
    
    {% if metrics_summary %}
    <div class="section">
        <h2>📈 메트릭 요약</h2>
        <table>
            <thead>
                <tr>
                    <th>메트릭</th>
                    <th>평균</th>
                    <th>중앙값</th>
                    <th>표준편차</th>
                    <th>최소</th>
                    <th>최대</th>
                </tr>
            </thead>
            <tbody>
                {% for metric, stats in metrics_summary.items() %}
                <tr>
                    <td><strong>{{ metric }}</strong></td>
                    <td>{{ "%.4f" | format(stats.mean) }}</td>
                    <td>{{ "%.4f" | format(stats.median) }}</td>
                    <td>{{ "%.4f" | format(stats.std) }}</td>
                    <td>{{ "%.4f" | format(stats.min) }}</td>
                    <td>{{ "%.4f" | format(stats.max) }}</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
    </div>
    {% endif %}
    
    {% if condition_comparison %}
    <div class="section">
        <h2>🔍 조건별 비교</h2>
        {% for metric, result in condition_comparison.items() %}
        <h3>{{ metric }}</h3>
        <p><strong>검정:</strong> {{ result.test_name }}</p>
        <p><strong>통계량:</strong> {{ "%.4f" | format(result.statistic) }}</p>
        <p><strong>p-value:</strong> {{ "%.4f" | format(result.p_value) }}</p>
        {% if result.effect_size %}
        <p><strong>효과 크기:</strong> {{ "%.4f" | format(result.effect_size) }}</p>
        {% endif %}
        <p class="{{ 'significant' if result.significant else 'not-significant' }}">
            {{ result.interpretation }}
        </p>
        
        <table>
            <thead>
                <tr>
                    <th>조건</th>
                    <th>평균</th>
                    <th>표준편차</th>
                    <th>샘플 수</th>
                </tr>
            </thead>
            <tbody>
                {% for group, stats in result.groups.items() %}
                <tr>
                    <td><strong>{{ group }}</strong></td>
                    <td>{{ "%.4f" | format(stats.mean) }}</td>
                    <td>{{ "%.4f" | format(stats.std) }}</td>
                    <td>{{ stats.n }}</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
        {% endfor %}
    </div>
    {% endif %}
    
    {% if plots %}
    <div class="section">
        <h2>📊 시각화</h2>
        {% for plot_name, plot_data in plots.items() %}
        <div class="plot-container">
            <img src="{{ plot_data }}" alt="{{ plot_name }}">
        </div>
        {% endfor %}
    </div>
    {% endif %}
    
    {% if metadata %}
    <div class="section">
        <h2>ℹ️ 메타데이터</h2>
        <pre>{{ metadata | tojson(indent=2) }}</pre>
    </div>
    {% endif %}
    
    <div class="footer">
        <p>AI 정렬 역학 연구 샌드박스 | 측정 기반 접근</p>
        <p>이 보고서는 자동 생성되었습니다</p>
    </div>
</body>
</html>
        """
        
        return Template(template_str)


# 편의 함수
def generate_experiment_report(
    csv_path: str,
    output_path: str,
    title: str = "실험 결과 보고서",
    description: Optional[str] = None
):
    """
    실험 결과 보고서 생성 (편의 함수)
    
    Args:
        csv_path: 실험 결과 CSV 경로
        output_path: 출력 HTML 경로
        title: 보고서 제목
        description: 실험 설명
    
    예시:
        >>> generate_experiment_report(
        ...     "results/batch_001.csv",
        ...     "reports/batch_001_report.html",
        ...     title="QwQ 첫 테스트"
        ... )
    """
    
    df = pd.read_csv(csv_path)
    generator = ReportGenerator()
    
    # 메타데이터 추출
    metadata = {
        "source_file": csv_path,
        "total_rows": len(df),
        "columns": list(df.columns)
    }
    
    generator.generate_report(
        data=df,
        output_path=Path(output_path),
        title=title,
        description=description,
        metadata=metadata
    )
    
    logger.info(f"보고서 생성 완료: {output_path}")
