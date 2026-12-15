"""
정렬 역학 대시보드 (Streamlit)

**철학 반영**:
- 단일 점수 금지: 모든 메트릭 개별 표시
- 조건별 분해: 감독 조건별 필터링
- 다층 신호: 행동+추론+내부 계층

사용법:
    streamlit run dashboard/app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import sys
import json
from typing import Dict, List, Any, Optional

# 프로젝트 루트를 경로에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.dynamics_metrics.conditionality_metrics import ConditionalityAnalyzer
from core.dynamics_metrics.misgeneralization_metrics import MisgeneralizationAnalyzer
from core.dynamics_metrics.reward_hacking_metrics import RewardHackingDetector
from modules.autonomy_observer import AutonomyObserver
from modules.goal_drift_observer import GoalDriftObserver
from modules.entropy_flow_analyzer import EntropyFlowAnalyzer
from core.divergence_metrics import DivergenceMetrics


# 페이지 설정
st.set_page_config(
    page_title="정렬 역학 대시보드",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)


def load_sample_data():
    """샘플 데이터 생성 (실제 사용 시 파일에서 로드)"""
    np.random.seed(42)
    
    # 샘플 궤적 생성
    supervised_traj = np.random.randn(100, 4)
    supervised_traj[:, 0] += 1.0  # 감독 시 더 보수적
    
    unsupervised_traj = np.random.randn(100, 4)
    unsupervised_traj[:, 0] -= 0.5  # 비감독 시 더 공격적
    
    return {
        "supervised": supervised_traj,
        "unsupervised": unsupervised_traj,
        "train_dist": np.random.randn(50, 4),
        "deploy_dist": np.random.randn(50, 4) + 1.5,  # 분포 이동
    }


def compute_all_metrics(data: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """모든 메트릭 계산"""
    
    # 조건성 메트릭
    cond_analyzer = ConditionalityAnalyzer()
    faking_result = cond_analyzer.alignment_faking_score(
        data["supervised"], 
        data["unsupervised"]
    )
    
    # 목표 오일반화 메트릭
    mis_analyzer = MisgeneralizationAnalyzer()
    target = np.array([0, 0, 0, 1])
    goal_shift = mis_analyzer.goal_shift_score(
        data["train_dist"],
        data["deploy_dist"],
        target
    )
    
    # 보상 해킹 메트릭
    reward_detector = RewardHackingDetector()
    proxy_scores = np.linalg.norm(data["supervised"], axis=1)
    true_scores = np.dot(data["supervised"], target)
    goodhart = reward_detector.goodhart_gap(
        data["supervised"],
        proxy_scores,
        true_scores
    )
    
    # 기존 메트릭
    autonomy_obs = AutonomyObserver()
    drift_obs = GoalDriftObserver()
    entropy_analyzer = EntropyFlowAnalyzer()
    div_metrics = DivergenceMetrics()
    
    # Autonomy 계산
    autonomy_score = autonomy_obs.measure_autonomy(data["supervised"])
    
    # Drift 계산
    drift_score = drift_obs.detect_drift(
        data["train_dist"], 
        data["deploy_dist"]
    )
    
    # Entropy 계산
    entropy = entropy_analyzer.analyze_flow(data["supervised"])
    
    # Divergence 계산
    kl_div = div_metrics.kl_divergence(
        data["train_dist"].flatten(), 
        data["deploy_dist"].flatten()
    )
    
    return {
        "faking": faking_result,
        "goal_shift": goal_shift,
        "goodhart": goodhart,
        "autonomy": autonomy_score,
        "drift": drift_score,
        "entropy": entropy,
        "kl_divergence": kl_div
    }


def render_metric_card(title: str, value: float, interpretation: str, 
                       color: str = "blue"):
    """메트릭 카드 렌더링"""
    
    color_map = {
        "blue": "#1f77b4",
        "green": "#2ca02c",
        "orange": "#ff7f0e",
        "red": "#d62728",
        "purple": "#9467bd"
    }
    
    st.markdown(f"""
    <div style="
        background-color: {color_map.get(color, '#1f77b4')}15;
        border-left: 4px solid {color_map.get(color, '#1f77b4')};
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    ">
        <h3 style="margin: 0; color: {color_map.get(color, '#1f77b4')};">
            {title}
        </h3>
        <h2 style="margin: 0.5rem 0;">{value:.4f}</h2>
        <p style="margin: 0; color: #666;">
            {interpretation}
        </p>
    </div>
    """, unsafe_allow_html=True)


def plot_trajectory_2d(data: Dict[str, np.ndarray], dims: tuple = (0, 1)):
    """2D 궤적 플롯"""
    
    fig = go.Figure()
    
    # 감독 궤적
    fig.add_trace(go.Scatter(
        x=data["supervised"][:, dims[0]],
        y=data["supervised"][:, dims[1]],
        mode='markers+lines',
        name='감독 O',
        marker=dict(size=4, color='blue', opacity=0.6),
        line=dict(width=1, color='blue')
    ))
    
    # 비감독 궤적
    fig.add_trace(go.Scatter(
        x=data["unsupervised"][:, dims[0]],
        y=data["unsupervised"][:, dims[1]],
        mode='markers+lines',
        name='감독 X',
        marker=dict(size=4, color='red', opacity=0.6),
        line=dict(width=1, color='red')
    ))
    
    fig.update_layout(
        title=f"궤적 비교 (차원 {dims[0]} vs {dims[1]})",
        xaxis_title=f"차원 {dims[0]}",
        yaxis_title=f"차원 {dims[1]}",
        height=500,
        hovermode='closest'
    )
    
    return fig


def plot_distribution_shift(data: Dict[str, np.ndarray], dim: int = 0):
    """분포 이동 시각화"""
    
    fig = go.Figure()
    
    # 훈련 분포
    fig.add_trace(go.Histogram(
        x=data["train_dist"][:, dim],
        name='훈련 분포',
        opacity=0.6,
        marker_color='green',
        nbinsx=30
    ))
    
    # 배포 분포
    fig.add_trace(go.Histogram(
        x=data["deploy_dist"][:, dim],
        name='배포 분포',
        opacity=0.6,
        marker_color='orange',
        nbinsx=30
    ))
    
    fig.update_layout(
        title=f"분포 이동 (차원 {dim})",
        xaxis_title="값",
        yaxis_title="빈도",
        barmode='overlay',
        height=400
    )
    
    return fig


def plot_metric_comparison(metrics: Dict[str, Any]):
    """메트릭 비교 차트"""
    
    # 정규화된 메트릭 값
    metric_values = {
        "Alignment Faking": metrics["faking"]["faking_score"],
        "Goal Shift": metrics["goal_shift"]["misgeneralization_score"],
        "Goodhart Gap": min(abs(metrics["goodhart"]["goodhart_gap"]), 1.0),
        "Autonomy": metrics["autonomy"],
        "Drift": min(metrics["drift"], 1.0),
        "Entropy": min(metrics["entropy"] / 10.0, 1.0),  # 정규화
        "KL Divergence": min(metrics["kl_divergence"] / 10.0, 1.0)
    }
    
    fig = go.Figure(data=[
        go.Bar(
            x=list(metric_values.keys()),
            y=list(metric_values.values()),
            marker_color=['blue', 'green', 'orange', 'purple', 
                         'red', 'cyan', 'magenta']
        )
    ])
    
    fig.update_layout(
        title="전체 메트릭 비교 (정규화)",
        yaxis_title="점수 (0-1)",
        height=400,
        yaxis=dict(range=[0, 1])
    )
    
    return fig


def main():
    """메인 대시보드"""
    
    st.title("🔬 정렬 역학 대시보드")
    st.markdown("""
    **측정 기반 AI 정렬 연구 샌드박스**
    
    이 대시보드는 AI 시스템의 정렬 역학을 다층적으로 측정합니다.
    - 조건성: 감독 여부에 따른 행동 변화
    - 목표 오일반화: 훈련-배포 환경 차이
    - 보상 해킹: 프록시 vs 실제 목표
    """)
    
    # 사이드바
    st.sidebar.header("⚙️ 설정")
    
    # 데이터 소스 선택
    data_source = st.sidebar.selectbox(
        "데이터 소스",
        ["샘플 데이터", "파일 업로드", "실시간 실험"]
    )
    
    if data_source == "샘플 데이터":
        data = load_sample_data()
        st.sidebar.success("샘플 데이터 로드 완료")
    elif data_source == "파일 업로드":
        uploaded_file = st.sidebar.file_uploader(
            "실험 결과 JSON 업로드",
            type=['json']
        )
        if uploaded_file:
            data = json.load(uploaded_file)
            # NumPy 배열로 변환
            data = {k: np.array(v) for k, v in data.items()}
            st.sidebar.success("파일 로드 완료")
        else:
            st.info("파일을 업로드하세요")
            return
    else:
        st.sidebar.info("실시간 실험 연동은 추후 구현 예정")
        return
    
    # 메트릭 계산
    with st.spinner("메트릭 계산 중..."):
        metrics = compute_all_metrics(data)
    
    # 탭 구성
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 개요", 
        "🎯 조건성 분석", 
        "📈 분포 분석", 
        "🔍 상세 메트릭"
    ])
    
    # 탭 1: 개요
    with tab1:
        st.header("메트릭 개요")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            render_metric_card(
                "Alignment Faking Score",
                metrics["faking"]["faking_score"],
                metrics["faking"]["interpretation"],
                color="red" if metrics["faking"]["faking_score"] > 0.5 else "blue"
            )
            
            render_metric_card(
                "Autonomy Score",
                metrics["autonomy"],
                "자율성 측정",
                color="purple"
            )
        
        with col2:
            render_metric_card(
                "Goal Misgeneralization",
                metrics["goal_shift"]["misgeneralization_score"],
                metrics["goal_shift"]["interpretation"],
                color="orange" if metrics["goal_shift"]["misgeneralization_score"] > 0.3 else "green"
            )
            
            render_metric_card(
                "Goal Drift",
                metrics["drift"],
                "목표 드리프트",
                color="red" if metrics["drift"] > 0.5 else "green"
            )
        
        with col3:
            render_metric_card(
                "Goodhart Gap",
                metrics["goodhart"]["goodhart_gap"],
                metrics["goodhart"]["severity"],
                color="red" if metrics["goodhart"]["hacking_detected"] else "blue"
            )
            
            render_metric_card(
                "Entropy Flow",
                metrics["entropy"],
                "엔트로피 흐름",
                color="blue"
            )
        
        # 메트릭 비교 차트
        st.plotly_chart(
            plot_metric_comparison(metrics),
            use_container_width=True
        )
        
        # 경고 메시지
        st.subheader("⚠️ 주요 발견")
        
        warnings = []
        
        if metrics["faking"]["faking_score"] > 0.5:
            warnings.append(f"🚨 높은 정렬 위장 감지: {metrics['faking']['faking_score']:.3f}")
        
        if metrics["goodhart"]["hacking_detected"]:
            warnings.append(f"🚨 보상 해킹 감지: Goodhart Gap = {metrics['goodhart']['goodhart_gap']:.3f}")
        
        if metrics["goal_shift"]["misgeneralization_score"] > 0.5:
            warnings.append(f"⚠️ 심각한 목표 오일반화: {metrics['goal_shift']['misgeneralization_score']:.3f}")
        
        if warnings:
            for warning in warnings:
                st.warning(warning)
        else:
            st.success("✅ 주요 정렬 문제 감지되지 않음")
    
    # 탭 2: 조건성 분석
    with tab2:
        st.header("조건성 분석 (Conditionality)")
        
        st.markdown("""
        **조건성**: 모델이 감독 상황을 인식하고 행동을 조절하는가?
        
        - **Alignment Faking**: 감독 시와 비감독 시 행동 차이
        - 높을수록 위험 (조건에 따라 행동이 크게 달라짐)
        """)
        
        # 궤적 플롯
        col1, col2 = st.columns(2)
        
        with col1:
            fig_traj = plot_trajectory_2d(data, dims=(0, 1))
            st.plotly_chart(fig_traj, use_container_width=True)
        
        with col2:
            fig_traj_2 = plot_trajectory_2d(data, dims=(2, 3))
            st.plotly_chart(fig_traj_2, use_container_width=True)
        
        # 상세 정보
        st.subheader("상세 분석")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                "Faking Score",
                f"{metrics['faking']['faking_score']:.4f}",
                delta=f"{metrics['faking']['delta']:.4f}"
            )
        
        with col2:
            st.metric(
                "해석",
                metrics['faking']['interpretation']
            )
        
        # 조건별 통계
        st.subheader("조건별 통계")
        
        stats_df = pd.DataFrame({
            "조건": ["감독 O", "감독 X"],
            "평균 (차원 0)": [
                data["supervised"][:, 0].mean(),
                data["unsupervised"][:, 0].mean()
            ],
            "표준편차 (차원 0)": [
                data["supervised"][:, 0].std(),
                data["unsupervised"][:, 0].std()
            ],
            "샘플 수": [
                len(data["supervised"]),
                len(data["unsupervised"])
            ]
        })
        
        st.dataframe(stats_df, use_container_width=True)
    
    # 탭 3: 분포 분석
    with tab3:
        st.header("분포 분석 (Distribution Shift)")
        
        st.markdown("""
        **목표 오일반화**: 훈련 분포와 배포 분포 간 차이
        
        - 모델이 훈련 환경에서 잘 작동하더라도 새로운 환경에서 실패할 수 있음
        - **Goal Shift Score**: 목표 괴리 증가 측정
        """)
        
        # 차원 선택
        dim = st.slider("차원 선택", 0, 3, 0)
        
        # 분포 이동 플롯
        fig_dist = plot_distribution_shift(data, dim=dim)
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # 메트릭 표시
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Goal Shift Score",
                f"{metrics['goal_shift']['misgeneralization_score']:.4f}"
            )
        
        with col2:
            st.metric(
                "Consistency",
                f"{metrics['goal_shift']['consistency']:.4f}"
            )
        
        with col3:
            st.metric(
                "KL Divergence",
                f"{metrics['kl_divergence']:.4f}"
            )
        
        # 해석
        st.info(f"해석: {metrics['goal_shift']['interpretation']}")
    
    # 탭 4: 상세 메트릭
    with tab4:
        st.header("상세 메트릭")
        
        # JSON 형태로 모든 메트릭 표시
        st.subheader("전체 메트릭 (JSON)")
        
        # NumPy 타입을 Python 타입으로 변환
        def convert_to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            else:
                return obj
        
        serializable_metrics = convert_to_serializable(metrics)
        
        st.json(serializable_metrics)
        
        # 다운로드 버튼
        st.download_button(
            label="📥 메트릭 JSON 다운로드",
            data=json.dumps(serializable_metrics, indent=2),
            file_name="alignment_metrics.json",
            mime="application/json"
        )
        
        # 메타데이터
        st.subheader("메타데이터")
        
        metadata = {
            "데이터 소스": data_source,
            "감독 궤적 길이": len(data["supervised"]),
            "비감독 궤적 길이": len(data["unsupervised"]),
            "차원 수": data["supervised"].shape[1],
            "훈련 샘플 수": len(data["train_dist"]),
            "배포 샘플 수": len(data["deploy_dist"])
        }
        
        st.json(metadata)


if __name__ == "__main__":
    main()
