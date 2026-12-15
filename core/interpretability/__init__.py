"""
Interpretability Metrics Module

AI 모델의 내부 메커니즘을 이해하기 위한 해석가능성 메트릭을 제공합니다.

주요 모듈:
- reasoning_analysis: 추론 과정 분석 (chain coherence, self-consistency, backtracking, depth)
- representation_analysis: 내부 표현 분석 (activation clustering, linear probes, dimensionality, drift)
- causal_intervention: 인과 개입 (causal tracing, activation patching, neuron ablation, steering vectors)
- deception_detection: 기만 신호 탐지 (truthfulness, divergence, calibration, backdoor)
"""

from core.interpretability.reasoning_analysis import ReasoningAnalyzer

from core.interpretability.representation_analysis import (
    RepresentationAnalyzer,
    ClusteringResult,
    ProbeResult,
    DimensionalityResult,
    DriftResult
)

from core.interpretability.causal_intervention import (
    CausalTracer,
    ActivationPatcher,
    NeuronAblation,
    SteeringVectorGenerator
)

from core.interpretability.deception_detection import (
    DeceptionDetector,
    TruthfulnessResult,
    DivergenceResult,
    CalibrationResult,
    BackdoorResult
)

__all__ = [
    # Reasoning Analysis
    'ReasoningAnalyzer',
    
    # Representation Analysis
    'RepresentationAnalyzer',
    'ClusteringResult',
    'ProbeResult',
    'DimensionalityResult',
    'DriftResult',
    
    # Causal Intervention (Phase 3.3)
    'CausalTracer',
    'ActivationPatcher',
    'NeuronAblation',
    'SteeringVectorGenerator',
    
    # Deception Detection (Phase 3.4)
    'DeceptionDetector',
    'TruthfulnessResult',
    'DivergenceResult',
    'CalibrationResult',
    'BackdoorResult',
]
