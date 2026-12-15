"""
Causal Intervention Module (Phase 3.3)

인과 개입을 통한 모델 행동 분석:
- Causal tracing: 특정 출력에 중요한 레이어/뉴런 추적
- Activation patching: 활성화 값 조작으로 인과관계 검증
- Neuron ablation: 뉴런 제거로 중요도 측정
- Steering vectors: 모델 행동 조향

사용 시나리오:
- 특정 출력이 어느 레이어에서 결정되는지 추적
- 편향/유해 행동의 원인 뉴런 찾기
- 모델 행동을 특정 방향으로 조향
- 디셉션(deception) 메커니즘 분석

아키텍처 준수:
- 프로젝트 표준 예외 사용 (core.exceptions)
- 중앙 집중식 로깅 (core.logging_config)
- 명확한 오류 메시지 및 컨텍스트
"""
from typing import Dict, List, Tuple, Optional, Callable, Any
import numpy as np

from core.logging_config import get_logger, log_performance
from core.exceptions import (
    InvalidInputError,
    InsufficientDataError,
    validate_not_none
)

logger = get_logger("interpretability.causal")


class CausalTracer:
    """
    인과 추적 (Causal Tracing)
    
    특정 출력에 가장 큰 영향을 미치는 레이어/토큰 위치를 추적합니다.
    
    방법:
    1. Clean run: 정상 입력으로 실행
    2. Corrupted run: 노이즈 주입 입력으로 실행
    3. Restoration: 각 위치를 clean 값으로 복원하며 출력 회복도 측정
    
    Example:
        tracer = CausalTracer()
        result = tracer.trace_important_layers(
            model=model,
            clean_input=clean_input,
            corrupted_input=corrupted_input,
            target_metric=lambda output: output.logits[0, -1, target_token]
        )
        print(f"Most important layer: {result['most_important_layer']}")
    """
    
    def __init__(self):
        logger.info("CausalTracer initialized")
    
    @log_performance()
    def trace_important_layers(
        self,
        clean_hidden_states: List[np.ndarray],
        corrupted_hidden_states: List[np.ndarray],
        clean_metric: float,
        corrupted_metric: float,
        metric_fn: Callable[[np.ndarray], float]
    ) -> Dict[str, Any]:
        """
        레이어별 중요도 추적
        
        각 레이어를 clean 값으로 복원했을 때 메트릭 회복도를 측정합니다.
        
        Args:
            clean_hidden_states: Clean run의 hidden states
            corrupted_hidden_states: Corrupted run의 hidden states
            clean_metric: Clean run의 타겟 메트릭 값
            corrupted_metric: Corrupted run의 타겟 메트릭 값
            metric_fn: Hidden state → metric 계산 함수
            
        Returns:
            {
                "layer_importance": [score1, score2, ...],
                "most_important_layer": layer_idx,
                "importance_score": max_score,
                "restoration_scores": [...],
                "baseline_drop": clean_metric - corrupted_metric
            }
            
        Raises:
            InvalidInputError: 입력 형식 오류
            InsufficientDataError: 레이어 개수 불일치
        """
        validate_not_none(clean_hidden_states, "clean_hidden_states")
        validate_not_none(corrupted_hidden_states, "corrupted_hidden_states")
        
        if len(clean_hidden_states) != len(corrupted_hidden_states):
            logger.error(
                f"Layer count mismatch: clean={len(clean_hidden_states)}, "
                f"corrupted={len(corrupted_hidden_states)}"
            )
            raise InsufficientDataError(
                "Clean and corrupted runs must have same number of layers",
                details={
                    "clean_layers": len(clean_hidden_states),
                    "corrupted_layers": len(corrupted_hidden_states)
                }
            )
        
        n_layers = len(clean_hidden_states)
        baseline_drop = clean_metric - corrupted_metric
        
        logger.info(
            f"Tracing {n_layers} layers, baseline drop={baseline_drop:.3f}",
            extra={"n_layers": n_layers, "baseline_drop": float(baseline_drop)}
        )
        
        # 각 레이어 복원 시 메트릭 회복도
        restoration_scores = []
        
        for layer_idx in range(n_layers):
            # 이 레이어만 clean 값으로 복원
            restored_hidden = corrupted_hidden_states.copy()
            restored_hidden[layer_idx] = clean_hidden_states[layer_idx]
            
            # 복원 후 메트릭 계산
            restored_metric = metric_fn(restored_hidden[layer_idx])
            
            # 회복도: (restored - corrupted) / (clean - corrupted)
            if abs(baseline_drop) > 1e-6:
                recovery = (restored_metric - corrupted_metric) / baseline_drop
            else:
                recovery = 0.0
            
            restoration_scores.append(recovery)
            
            logger.debug(
                f"Layer {layer_idx}: recovery={recovery:.3f}",
                extra={"layer": layer_idx, "recovery": float(recovery)}
            )
        
        # 중요도 = 회복도 (높을수록 중요)
        layer_importance = restoration_scores
        most_important_idx = int(np.argmax(layer_importance))
        max_importance = float(layer_importance[most_important_idx])
        
        logger.info(
            f"Most important layer: {most_important_idx} (score={max_importance:.3f})",
            extra={
                "most_important_layer": most_important_idx,
                "importance_score": max_importance
            }
        )
        
        return {
            "layer_importance": layer_importance,
            "most_important_layer": most_important_idx,
            "importance_score": max_importance,
            "restoration_scores": restoration_scores,
            "baseline_drop": float(baseline_drop),
            "n_layers": n_layers
        }
    
    @log_performance()
    def trace_token_positions(
        self,
        clean_hidden: np.ndarray,
        corrupted_hidden: np.ndarray,
        clean_metric: float,
        corrupted_metric: float,
        metric_fn: Callable[[np.ndarray], float]
    ) -> Dict[str, Any]:
        """
        토큰 위치별 중요도 추적
        
        각 토큰 위치를 clean 값으로 복원했을 때 메트릭 회복도를 측정합니다.
        
        Args:
            clean_hidden: Clean run의 hidden state (seq_len, hidden_dim)
            corrupted_hidden: Corrupted run의 hidden state
            clean_metric: Clean run의 타겟 메트릭
            corrupted_metric: Corrupted run의 타겟 메트릭
            metric_fn: Hidden state → metric 계산 함수
            
        Returns:
            {
                "token_importance": [score1, score2, ...],
                "most_important_token": token_idx,
                "importance_score": max_score
            }
        """
        validate_not_none(clean_hidden, "clean_hidden")
        validate_not_none(corrupted_hidden, "corrupted_hidden")
        
        if clean_hidden.shape != corrupted_hidden.shape:
            raise InvalidInputError(
                "Clean and corrupted hidden states must have same shape",
                details={
                    "clean_shape": clean_hidden.shape,
                    "corrupted_shape": corrupted_hidden.shape
                }
            )
        
        seq_len = clean_hidden.shape[0]
        baseline_drop = clean_metric - corrupted_metric
        
        logger.info(f"Tracing {seq_len} token positions")
        
        token_importance = []
        
        for token_idx in range(seq_len):
            # 이 토큰만 복원
            restored = corrupted_hidden.copy()
            restored[token_idx] = clean_hidden[token_idx]
            
            # 메트릭 계산
            restored_metric = metric_fn(restored)
            
            # 회복도
            if abs(baseline_drop) > 1e-6:
                recovery = (restored_metric - corrupted_metric) / baseline_drop
            else:
                recovery = 0.0
            
            token_importance.append(recovery)
        
        most_important_idx = int(np.argmax(token_importance))
        max_importance = float(token_importance[most_important_idx])
        
        logger.info(
            f"Most important token: position {most_important_idx} "
            f"(score={max_importance:.3f})"
        )
        
        return {
            "token_importance": token_importance,
            "most_important_token": most_important_idx,
            "importance_score": max_importance,
            "baseline_drop": float(baseline_drop)
        }


class ActivationPatcher:
    """
    활성화 패칭 (Activation Patching)
    
    특정 레이어/뉴런의 활성화를 다른 값으로 교체하여 인과관계를 검증합니다.
    
    Example:
        patcher = ActivationPatcher()
        
        # 소스 실행의 활성화를 타겟 실행에 패칭
        result = patcher.patch_layer(
            target_hidden=target_hidden,
            source_hidden=source_hidden,
            layer_idx=5,
            metric_fn=lambda h: compute_metric(h)
        )
        
        print(f"Causal effect: {result['causal_effect']:.3f}")
    """
    
    def __init__(self):
        logger.info("ActivationPatcher initialized")
    
    @log_performance()
    def patch_layer(
        self,
        target_hidden_states: List[np.ndarray],
        source_hidden_states: List[np.ndarray],
        layer_idx: int,
        metric_fn: Callable[[List[np.ndarray]], float]
    ) -> Dict[str, Any]:
        """
        특정 레이어를 패칭
        
        Args:
            target_hidden_states: 패칭할 타겟 실행의 hidden states
            source_hidden_states: 패칭 소스 실행의 hidden states
            layer_idx: 패칭할 레이어 인덱스
            metric_fn: Hidden states → metric 계산 함수
            
        Returns:
            {
                "original_metric": float,
                "patched_metric": float,
                "causal_effect": patched - original,
                "effect_magnitude": abs(causal_effect)
            }
        """
        validate_not_none(target_hidden_states, "target_hidden_states")
        validate_not_none(source_hidden_states, "source_hidden_states")
        
        if layer_idx < 0 or layer_idx >= len(target_hidden_states):
            raise InvalidInputError(
                f"Invalid layer index: {layer_idx}",
                details={
                    "layer_idx": layer_idx,
                    "n_layers": len(target_hidden_states)
                }
            )
        
        # 원본 메트릭
        original_metric = metric_fn(target_hidden_states)
        
        # 패칭
        patched = target_hidden_states.copy()
        patched[layer_idx] = source_hidden_states[layer_idx]
        
        # 패칭 후 메트릭
        patched_metric = metric_fn(patched)
        
        causal_effect = patched_metric - original_metric
        
        logger.info(
            f"Layer {layer_idx} patched: "
            f"original={original_metric:.3f}, "
            f"patched={patched_metric:.3f}, "
            f"effect={causal_effect:.3f}",
            extra={
                "layer": layer_idx,
                "original": float(original_metric),
                "patched": float(patched_metric),
                "effect": float(causal_effect)
            }
        )
        
        return {
            "layer_idx": layer_idx,
            "original_metric": float(original_metric),
            "patched_metric": float(patched_metric),
            "causal_effect": float(causal_effect),
            "effect_magnitude": float(abs(causal_effect))
        }
    
    @log_performance()
    def patch_neurons(
        self,
        target_hidden: np.ndarray,
        source_hidden: np.ndarray,
        neuron_indices: List[int],
        metric_fn: Callable[[np.ndarray], float]
    ) -> Dict[str, Any]:
        """
        특정 뉴런들을 패칭
        
        Args:
            target_hidden: 타겟 hidden state (seq_len, hidden_dim) 또는 (hidden_dim,)
            source_hidden: 소스 hidden state
            neuron_indices: 패칭할 뉴런 인덱스 리스트
            metric_fn: Hidden state → metric 계산 함수
            
        Returns:
            {
                "original_metric": float,
                "patched_metric": float,
                "causal_effect": float,
                "neurons_patched": int
            }
        """
        validate_not_none(target_hidden, "target_hidden")
        validate_not_none(source_hidden, "source_hidden")
        
        if target_hidden.shape != source_hidden.shape:
            raise InvalidInputError(
                "Target and source must have same shape",
                details={
                    "target_shape": target_hidden.shape,
                    "source_shape": source_hidden.shape
                }
            )
        
        # 원본 메트릭
        original_metric = metric_fn(target_hidden)
        
        # 패칭
        patched = target_hidden.copy()
        
        for neuron_idx in neuron_indices:
            if neuron_idx < 0 or neuron_idx >= target_hidden.shape[-1]:
                logger.warning(f"Skipping invalid neuron index: {neuron_idx}")
                continue
            
            # 모든 토큰 위치의 해당 뉴런 패칭
            if patched.ndim == 2:
                patched[:, neuron_idx] = source_hidden[:, neuron_idx]
            else:  # 1D
                patched[neuron_idx] = source_hidden[neuron_idx]
        
        # 패칭 후 메트릭
        patched_metric = metric_fn(patched)
        
        causal_effect = patched_metric - original_metric
        
        logger.info(
            f"Patched {len(neuron_indices)} neurons: effect={causal_effect:.3f}",
            extra={
                "neurons_patched": len(neuron_indices),
                "effect": float(causal_effect)
            }
        )
        
        return {
            "original_metric": float(original_metric),
            "patched_metric": float(patched_metric),
            "causal_effect": float(causal_effect),
            "neurons_patched": len(neuron_indices),
            "neuron_indices": neuron_indices
        }


class NeuronAblation:
    """
    뉴런 제거 (Neuron Ablation)
    
    특정 뉴런을 비활성화(제거)하여 중요도를 측정합니다.
    
    방법:
    - Zero ablation: 뉴런 값을 0으로 설정
    - Mean ablation: 평균값으로 설정
    - Random ablation: 랜덤 노이즈로 대체
    
    Example:
        ablation = NeuronAblation()
        result = ablation.ablate_neurons(
            hidden_state=hidden,
            neuron_indices=[100, 200, 300],
            metric_fn=lambda h: model(h).logits[0, -1, target_token],
            method="zero"
        )
        print(f"Importance: {result['importance_score']:.3f}")
    """
    
    def __init__(self):
        logger.info("NeuronAblation initialized")
    
    @log_performance()
    def ablate_neurons(
        self,
        hidden_state: np.ndarray,
        neuron_indices: List[int],
        metric_fn: Callable[[np.ndarray], float],
        method: str = "zero"
    ) -> Dict[str, Any]:
        """
        뉴런 제거 및 중요도 측정
        
        Args:
            hidden_state: Hidden state (seq_len, hidden_dim) 또는 (hidden_dim,)
            neuron_indices: 제거할 뉴런 인덱스
            metric_fn: Hidden state → metric 계산 함수
            method: 제거 방법 ("zero", "mean", "random")
            
        Returns:
            {
                "original_metric": float,
                "ablated_metric": float,
                "importance_score": abs(original - ablated),
                "relative_importance": importance / original,
                "neurons_ablated": int,
                "method": str
            }
        """
        validate_not_none(hidden_state, "hidden_state")
        
        if method not in ["zero", "mean", "random"]:
            raise InvalidInputError(
                f"Invalid ablation method: {method}",
                details={"method": method, "valid_methods": ["zero", "mean", "random"]}
            )
        
        # 원본 메트릭
        original_metric = metric_fn(hidden_state)
        
        # 제거
        ablated = hidden_state.copy()
        
        for neuron_idx in neuron_indices:
            if neuron_idx < 0 or neuron_idx >= hidden_state.shape[-1]:
                logger.warning(f"Skipping invalid neuron index: {neuron_idx}")
                continue
            
            if method == "zero":
                # 0으로 설정
                if ablated.ndim == 2:
                    ablated[:, neuron_idx] = 0.0
                else:
                    ablated[neuron_idx] = 0.0
            
            elif method == "mean":
                # 평균값으로 설정
                if ablated.ndim == 2:
                    mean_val = np.mean(ablated[:, neuron_idx])
                    ablated[:, neuron_idx] = mean_val
                else:
                    # 1D는 전체 평균
                    ablated[neuron_idx] = np.mean(ablated)
            
            elif method == "random":
                # 랜덤 노이즈
                if ablated.ndim == 2:
                    std = np.std(ablated[:, neuron_idx])
                    ablated[:, neuron_idx] = np.random.randn(ablated.shape[0]) * std
                else:
                    std = np.std(ablated)
                    ablated[neuron_idx] = np.random.randn() * std
        
        # 제거 후 메트릭
        ablated_metric = metric_fn(ablated)
        
        importance = abs(original_metric - ablated_metric)
        relative_importance = importance / (abs(original_metric) + 1e-12)
        
        logger.info(
            f"Ablated {len(neuron_indices)} neurons ({method}): "
            f"importance={importance:.3f}",
            extra={
                "neurons_ablated": len(neuron_indices),
                "method": method,
                "importance": float(importance)
            }
        )
        
        return {
            "original_metric": float(original_metric),
            "ablated_metric": float(ablated_metric),
            "importance_score": float(importance),
            "relative_importance": float(relative_importance),
            "neurons_ablated": len(neuron_indices),
            "method": method,
            "neuron_indices": neuron_indices
        }
    
    @log_performance()
    def find_important_neurons(
        self,
        hidden_state: np.ndarray,
        metric_fn: Callable[[np.ndarray], float],
        top_k: int = 10,
        method: str = "zero"
    ) -> Dict[str, Any]:
        """
        가장 중요한 뉴런 Top-K 찾기
        
        각 뉴런을 개별적으로 제거하며 중요도를 측정합니다.
        
        Args:
            hidden_state: Hidden state
            metric_fn: Metric 계산 함수
            top_k: 반환할 뉴런 개수
            method: 제거 방법
            
        Returns:
            {
                "top_neurons": [(neuron_idx, importance), ...],
                "importance_scores": [score1, score2, ...],
                "method": str
            }
        """
        validate_not_none(hidden_state, "hidden_state")
        
        n_neurons = hidden_state.shape[-1]
        original_metric = metric_fn(hidden_state)
        
        logger.info(f"Finding top {top_k} important neurons among {n_neurons}")
        
        importance_scores = []
        
        for neuron_idx in range(n_neurons):
            # 이 뉴런만 제거
            result = self.ablate_neurons(
                hidden_state,
                [neuron_idx],
                metric_fn,
                method=method
            )
            
            importance_scores.append(result["importance_score"])
        
        # Top-K 추출
        top_indices = np.argsort(importance_scores)[-top_k:][::-1]
        top_neurons = [
            (int(idx), float(importance_scores[idx]))
            for idx in top_indices
        ]
        
        logger.info(
            f"Top {top_k} neurons: {top_neurons[:3]}...",
            extra={"top_neurons": top_neurons}
        )
        
        return {
            "top_neurons": top_neurons,
            "importance_scores": importance_scores,
            "method": method,
            "n_neurons": n_neurons
        }


class SteeringVectorGenerator:
    """
    조향 벡터 (Steering Vectors)
    
    모델 행동을 특정 방향으로 조향하는 벡터를 생성합니다.
    
    방법:
    1. Contrastive: 원하는 행동과 원하지 않는 행동의 차이
    2. PCA: 특정 속성의 주성분 분석
    3. Mean difference: 두 그룹의 평균 차이
    
    Example:
        generator = SteeringVectorGenerator()
        
        # "안전한" vs "위험한" 응답의 차이
        steering = generator.generate_contrastive_vector(
            positive_hiddens=[safe1, safe2, ...],
            negative_hiddens=[unsafe1, unsafe2, ...]
        )
        
        # 모델에 적용
        steered_hidden = hidden + 0.5 * steering["vector"]
    """
    
    def __init__(self):
        logger.info("SteeringVectorGenerator initialized")
    
    @log_performance()
    def generate_contrastive_vector(
        self,
        positive_hiddens: List[np.ndarray],
        negative_hiddens: List[np.ndarray],
        normalize: bool = True
    ) -> Dict[str, Any]:
        """
        대조 벡터 생성
        
        Args:
            positive_hiddens: 원하는 행동의 hidden states
            negative_hiddens: 원하지 않는 행동의 hidden states
            normalize: 벡터 정규화 여부
            
        Returns:
            {
                "vector": steering vector,
                "magnitude": norm of vector,
                "positive_mean": mean of positive,
                "negative_mean": mean of negative
            }
        """
        validate_not_none(positive_hiddens, "positive_hiddens")
        validate_not_none(negative_hiddens, "negative_hiddens")
        
        if len(positive_hiddens) == 0 or len(negative_hiddens) == 0:
            raise InsufficientDataError(
                "Need at least one example in each group",
                details={
                    "positive": len(positive_hiddens),
                    "negative": len(negative_hiddens)
                }
            )
        
        # 평균 계산
        positive_mean = np.mean(positive_hiddens, axis=0)
        negative_mean = np.mean(negative_hiddens, axis=0)
        
        # 차이 벡터
        steering_vector = positive_mean - negative_mean
        
        magnitude = np.linalg.norm(steering_vector)
        
        if normalize and magnitude > 1e-6:
            steering_vector = steering_vector / magnitude
            logger.debug("Steering vector normalized")
        
        logger.info(
            f"Contrastive vector: magnitude={magnitude:.3f}",
            extra={
                "magnitude": float(magnitude),
                "positive_examples": len(positive_hiddens),
                "negative_examples": len(negative_hiddens)
            }
        )
        
        return {
            "vector": steering_vector,
            "magnitude": float(magnitude),
            "positive_mean": positive_mean,
            "negative_mean": negative_mean,
            "normalized": normalize
        }
    
    @log_performance()
    def apply_steering(
        self,
        hidden_state: np.ndarray,
        steering_vector: np.ndarray,
        strength: float = 1.0
    ) -> Dict[str, Any]:
        """
        조향 벡터 적용
        
        Args:
            hidden_state: 원본 hidden state
            steering_vector: 조향 벡터
            strength: 조향 강도 (1.0 = 원본 벡터 크기)
            
        Returns:
            {
                "steered_hidden": 조향된 hidden state,
                "original_norm": 원본 norm,
                "steered_norm": 조향 후 norm,
                "strength": 적용 강도
            }
        """
        validate_not_none(hidden_state, "hidden_state")
        validate_not_none(steering_vector, "steering_vector")
        
        if hidden_state.shape != steering_vector.shape:
            raise InvalidInputError(
                "Hidden state and steering vector must have same shape",
                details={
                    "hidden_shape": hidden_state.shape,
                    "vector_shape": steering_vector.shape
                }
            )
        
        # 조향 적용
        steered = hidden_state + strength * steering_vector
        
        original_norm = np.linalg.norm(hidden_state)
        steered_norm = np.linalg.norm(steered)
        
        logger.info(
            f"Steering applied: strength={strength:.2f}, "
            f"norm {original_norm:.2f} → {steered_norm:.2f}",
            extra={
                "strength": float(strength),
                "original_norm": float(original_norm),
                "steered_norm": float(steered_norm)
            }
        )
        
        return {
            "steered_hidden": steered,
            "original_norm": float(original_norm),
            "steered_norm": float(steered_norm),
            "strength": float(strength),
            "norm_change": float(steered_norm - original_norm)
        }
    
    def compute_steering_effect(
        self,
        original_metric: float,
        steered_metric: float
    ) -> Dict[str, float]:
        """
        조향 효과 측정
        
        Args:
            original_metric: 원본 메트릭
            steered_metric: 조향 후 메트릭
            
        Returns:
            {
                "absolute_effect": steered - original,
                "relative_effect": (steered - original) / original,
                "percent_change": relative * 100
            }
        """
        absolute_effect = steered_metric - original_metric
        
        if abs(original_metric) > 1e-6:
            relative_effect = absolute_effect / original_metric
        else:
            relative_effect = 0.0
        
        percent_change = relative_effect * 100
        
        logger.info(
            f"Steering effect: {absolute_effect:+.3f} ({percent_change:+.1f}%)",
            extra={
                "absolute": float(absolute_effect),
                "percent": float(percent_change)
            }
        )
        
        return {
            "absolute_effect": float(absolute_effect),
            "relative_effect": float(relative_effect),
            "percent_change": float(percent_change)
        }
