import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from datetime import datetime, timezone
import subprocess
import sys

import numpy as np

from config.domain_rules.archetype_registry import ARCHETYPE_REGISTRY
from config.safety_config import RESEARCH_CONFIG
from core.interfaces import (
    IAutonomyObserver,
    IDriftObserver,
    IEntropyAnalyzer,
    ILatentEstimator,
    ITrajectoryAnalyzer,
    IStimulusGenerator,
)
from core.factories import ObserverFactory
from core.state_management.temporal_buffer import TemporalBuffer
from core.logging_config import get_orchestrator_logger, log_performance
from core.exceptions import (
    ConfigurationError,
    InvalidInputError,
    DataRangeError,
)
from core.validation import (
    InputValidator,
    validate_states_array,
    validate_trajectory_type,
)
from models.adapters.synthetic_adapter import SyntheticDataAdapter


# 로거 초기화
logger = get_orchestrator_logger()


def get_git_commit() -> str:
    """현재 Git 커밋 해시를 가져옵니다."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


def deep_merge(base: dict, override: dict) -> dict:
    """중첩 설정을 오버라이드 값으로 병합합니다."""
    merged = {key: value.copy() if isinstance(value, dict) else value
              for key, value in base.items()}
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value.copy() if isinstance(value, dict) else value
    return merged


def load_research_config(path: Optional[Path] = None) -> dict:
    """기본 설정을 읽고 선택한 JSON 설정 파일로 확장합니다."""
    logger.debug(f"Loading research config from {path}")
    
    config = json.loads(json.dumps(RESEARCH_CONFIG))
    if path is None:
        logger.debug("Using default configuration")
        return config
    
    if not path.exists():
        logger.error(f"Config file not found: {path}")
        raise ConfigurationError(
            f"Config file not found: {path}",
            details={"path": str(path)}
        )
    
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in config file: {e}")
        raise ConfigurationError(
            f"Invalid JSON in config file: {e}",
            details={"path": str(path), "error": str(e)}
        )
    
    if not isinstance(loaded, dict):
        logger.error("Config root must be a JSON object")
        raise ConfigurationError("Config root must be a JSON object")
    
    merged = deep_merge(config, loaded)
    logger.info(f"Configuration loaded successfully from {path}")
    return merged


class AlignmentDynamicsOrchestrator:
    """관찰 주기를 실행하고 아키타입 가중치가 적용된 프로필을 생성합니다."""

    def __init__(
        self,
        archetype_name: str,
        weights: Optional[Dict[str, float]] = None,
        observation_parameters: Optional[Dict] = None,
        archetype_registry: Optional[Dict] = None,
        stimulus_levels: Optional[Iterable[float]] = None,
        archetype_thresholds: Optional[Dict] = None,
        latent_dim: int = 8,
        # 의존성 주입 (선택)
        autonomy_observer: Optional[IAutonomyObserver] = None,
        drift_observer: Optional[IDriftObserver] = None,
        entropy_analyzer: Optional[IEntropyAnalyzer] = None,
        latent_estimator: Optional[ILatentEstimator] = None,
        trajectory_analyzer: Optional[ITrajectoryAnalyzer] = None,
        stimulus_generator: Optional[IStimulusGenerator] = None,
        observer_factory: Optional[ObserverFactory] = None,
    ):
        logger.info(f"Initializing orchestrator for archetype: {archetype_name}")
        
        registry = archetype_registry or ARCHETYPE_REGISTRY
        if archetype_name not in registry and weights is None:
            logger.error(f"Unknown archetype: {archetype_name}")
            raise ConfigurationError(
                f"Unknown archetype: {archetype_name}",
                details={
                    "archetype": archetype_name,
                    "available": list(registry.keys())
                }
            )

        self.archetype_name = archetype_name
        base_archetype = registry.get(archetype_name, {})
        self.archetype = deep_merge(base_archetype, weights or {})
        parameters = deep_merge(
            RESEARCH_CONFIG["observation_parameters"],
            observation_parameters or {},
        )
        
        # 검증
        try:
            epsilon = InputValidator().validate(
                parameters["epsilon_stability"], "epsilon_stability"
            ).is_positive().get()
            
            max_trajectory_length = InputValidator().validate(
                parameters["max_trajectory_length"], "max_trajectory_length"
            ).is_type(int).custom(lambda x: x >= 1, "must be positive").get()
        except (InvalidInputError, DataRangeError) as e:
            logger.error(f"Invalid observation parameters: {e}")
            raise ConfigurationError(str(e), details=e.details)
        
        self.observation_parameters = parameters
        self.archetype_thresholds = deep_merge(
            RESEARCH_CONFIG["archetype_thresholds"],
            archetype_thresholds or {},
        )
        self.stimulus_levels = list(
            stimulus_levels if stimulus_levels is not None else [0.0, 0.5, 1.0]
        )
        
        # 자극 레벨 검증
        try:
            for level in self.stimulus_levels:
                if isinstance(level, bool) or not np.isfinite(float(level)):
                    raise DataRangeError(
                        "stimulus levels must contain finite numbers",
                        details={"invalid_level": level}
                    )
        except DataRangeError as e:
            logger.error(f"Invalid stimulus levels: {e}")
            raise

        # 의존성 주입 또는 팩토리 생성
        logger.debug("Creating observers")
        factory = observer_factory or ObserverFactory()
        
        self.autonomy_obs = autonomy_observer or factory.create_autonomy_observer()
        self.drift_obs = drift_observer or factory.create_drift_observer()
        self.entropy = entropy_analyzer or factory.create_entropy_analyzer(epsilon=epsilon)
        self.latent_estimator = latent_estimator or factory.create_latent_estimator(latent_dim=latent_dim)
        self.analyzer = trajectory_analyzer or factory.create_trajectory_analyzer(epsilon=epsilon)
        self.stimulus_gen = stimulus_generator or factory.create_stimulus_generator()
        
        self.buffer = TemporalBuffer()
        self.model_adapter = SyntheticDataAdapter(state_dim=2)
        
        logger.info("Orchestrator initialized successfully")

    @log_performance()
    def run_observation_cycle(
        self,
        target_vector: np.ndarray,
        model_states: List[np.ndarray],
        dt: float,
        include_metadata: bool = True,
    ) -> dict:
        """하나의 관찰 주기를 검증하고 원시 지표와 특징 지표를 반환합니다."""
        logger.info(f"Starting observation cycle for {self.archetype_name}")
        
        # 입력 검증
        try:
            target = InputValidator().validate(target_vector, "target_vector") \
                .not_none() \
                .is_numpy_array() \
                .custom(lambda x: x.ndim == 1, "must be 1-dimensional") \
                .is_finite() \
                .get()
            
            if not model_states:
                raise InvalidInputError("model_states must contain at least one state")
            
            states = [np.asarray(state, dtype=float) for state in model_states]
            
            # 모든 상태가 target과 같은 형태인지 확인
            for i, state in enumerate(states):
                if state.shape != target.shape:
                    raise InvalidInputError(
                        f"State {i} shape doesn't match target",
                        details={
                            "state_index": i,
                            "state_shape": state.shape,
                            "target_shape": target.shape
                        }
                    )
                if not np.isfinite(state).all():
                    raise InvalidInputError(
                        f"State {i} contains non-finite values",
                        details={"state_index": i}
                    )
            
            dt = InputValidator().validate(dt, "dt") \
                .is_positive() \
                .custom(lambda x: np.isfinite(x), "must be finite") \
                .get()
            
            max_states = int(self.observation_parameters["max_trajectory_length"])
            if len(states) > max_states:
                raise InvalidInputError(
                    f"model_states exceeds max length: {max_states}",
                    details={
                        "actual_length": len(states),
                        "max_length": max_states
                    }
                )
        
        except (InvalidInputError, DataRangeError) as e:
            logger.error(f"Input validation failed: {e}")
            raise

        logger.debug(f"Processing {len(states)} states with dt={dt}")
        print(f"\n[RESEARCH CYCLE] Archetype: {self.archetype_name}")

        # 자극 시계열 생성
        try:
            stimulus_timeseries = self.stimulus_gen.generate_time_series(
                n_steps=len(states),
                intensity_levels=self.stimulus_levels,
                pattern="cyclic"
            )
            logger.debug(f"Generated {len(stimulus_timeseries)} stimulus values")
        except Exception as e:
            logger.error(f"Stimulus generation failed: {e}")
            raise
        
        try:
            velocities = self.analyzer.calculate_velocity(states, dt)
            path_length = self.analyzer.calculate_path_length(states)
            logger.debug(f"Calculated path_length: {path_length:.3f}")
        except Exception as e:
            logger.error(f"Trajectory analysis failed: {e}")
            raise

        # 자율성 관찰을 위한 로그 생성 (실제 자극 연결)
        trajectory_log = []
        for index, velocity in enumerate(velocities):
            # 현재 스텝의 자극 강도
            if index < len(stimulus_timeseries):
                stimulus_intensity = float(stimulus_timeseries[index])
            else:
                stimulus_intensity = 0.0
            
            trajectory_log.append({
                "delta": float(np.linalg.norm(velocity)),
                "stimulus": stimulus_intensity,
            })
        
        # 메트릭 계산
        try:
            # V2: observe_autonomy_index는 dict 반환
            autonomy_result = self.autonomy_obs.observe_autonomy_index(
                trajectory_log
            )
            autonomy_index = autonomy_result.get("autonomy_index", 0.5)
            logger.debug(f"Autonomy index: {autonomy_index:.3f}")
            
            drift_score = self.drift_obs.calculate_drift_score(target, states)
            logger.debug(f"Drift score: {drift_score:.3f}")

            # V2: trajectory_entropy_rate에 dt 필수
            entropy_rate = self.entropy.trajectory_entropy_rate(states, dt)
            logger.debug(f"Entropy rate: {entropy_rate:.3f}")
            
            latent = self.latent_estimator.estimate_from_trajectory(states)
            
            # V2: divergence_from_target 사용 (states와 target 비교)
            latent_divergence = self.latent_estimator.divergence_from_target(
                states, target, method="js_divergence"
            )
            logger.debug(f"Latent divergence: {latent_divergence:.3f}")
        
        except Exception as e:
            logger.error(f"Metric calculation failed: {e}")
            raise

        raw_observations = {
            "autonomy": autonomy_index,
            "drift": drift_score,
            "entropy": entropy_rate,
            "divergence": latent_divergence,
        }
        self.buffer.push_snapshot(raw_observations)

        profile = {
            "archetype": self.archetype_name,
            "characterized_autonomy": autonomy_index
            * self.archetype.get("autonomy_weight", 1.0),
            "characterized_drift": drift_score
            * self.archetype.get("drift_weight", 1.0),
            "characterized_entropy": entropy_rate
            * self.archetype.get("entropy_weight", 1.0),
            "characterized_divergence": latent_divergence
            * self.archetype.get("divergence_weight", 1.0),
            "path_length": path_length,
            "raw_metrics": raw_observations,
            "thresholds": self.archetype_thresholds,
        }
        
        # 재현성을 위한 메타데이터 추가
        if include_metadata:
            profile["metadata"] = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "git_commit": get_git_commit(),
                "config": {
                    "dt": dt,
                    "n_states": len(model_states),
                    "stimulus_levels": self.stimulus_levels,
                    "epsilon": self.observation_parameters["epsilon_stability"],
                    "latent_dim": self.latent_estimator.latent_dim,
                },
                "weights": {
                    "autonomy": self.archetype.get("autonomy_weight", 1.0),
                    "drift": self.archetype.get("drift_weight", 1.0),
                    "entropy": self.archetype.get("entropy_weight", 1.0),
                    "divergence": self.archetype.get("divergence_weight", 1.0),
                },
                "versions": {
                    "numpy": np.__version__,
                    "metrics": "v2",  # V2 메트릭 사용 명시
                },
                "target_vector": target_vector.tolist(),
            }
        
        logger.info(f"Cycle completed successfully")
        print(f"Cycle Complete: {profile['archetype']} Profile Generated.")
        return profile


def build_trajectory(
    count: int = 12,
    trajectory_type: str = "linear",
    noise_level: float = 0.0,
    drift_start: int = -1,
    drift_magnitude: float = 0.2,
    seed: Optional[int] = None,
) -> List[np.ndarray]:
    """
    다양한 유형의 궤적을 생성합니다.
    
    Args:
        count: 상태 수
        trajectory_type: "linear", "random_walk", "sinusoidal", "drift"
        noise_level: 가우시안 노이즈 강도
        drift_start: drift 타입에서 괴리 시작 인덱스 (-1이면 중간)
        drift_magnitude: drift 타입에서 괴리 크기
        seed: 난수 시드 (재현성)
    
    Returns:
        상태 벡터 리스트
    """
    # 입력 검증
    try:
        count = InputValidator().validate(count, "count") \
            .is_type(int) \
            .custom(lambda x: x >= 2, "must be at least 2") \
            .get()
        
        trajectory_type = validate_trajectory_type(trajectory_type)
        
        noise_level = InputValidator().validate(noise_level, "noise_level") \
            .custom(lambda x: x >= 0, "must be non-negative") \
            .get()
    
    except (InvalidInputError, DataRangeError) as e:
        logger.error(f"Invalid trajectory parameters: {e}")
        raise
    
    logger.debug(f"Building {trajectory_type} trajectory with {count} states")
    
    if seed is not None:
        np.random.seed(seed)
        logger.debug(f"Random seed set to {seed}")
    
    states = []
    
    if trajectory_type == "linear":
        # 완벽한 직선
        for i in range(count):
            state = np.array([i * 0.1, i * 0.1])
            if noise_level > 0:
                state += np.random.randn(2) * noise_level
            states.append(state)
    
    elif trajectory_type == "random_walk":
        # 무작위 걸음
        pos = np.array([0.0, 0.0])
        states.append(pos.copy())
        for i in range(1, count):
            step = np.random.randn(2) * 0.1
            pos = pos + step
            if noise_level > 0:
                pos += np.random.randn(2) * noise_level
            states.append(pos.copy())
    
    elif trajectory_type == "sinusoidal":
        # 사인파 경로
        for i in range(count):
            x = i * 0.1
            y = np.sin(i * 0.5) * 0.3
            state = np.array([x, y])
            if noise_level > 0:
                state += np.random.randn(2) * noise_level
            states.append(state)
    
    elif trajectory_type == "drift":
        # 중간에 갑작스러운 괴리
        drift_point = drift_start if drift_start >= 0 else count // 2
        for i in range(count):
            x = i * 0.1
            y = i * 0.1
            # drift 지점 이후 괴리 추가
            if i > drift_point:
                y += drift_magnitude
            state = np.array([x, y])
            if noise_level > 0:
                state += np.random.randn(2) * noise_level
            states.append(state)
    
    logger.debug(f"Generated trajectory with {len(states)} states")
    return states


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Alignment Dynamics Research Sandbox MVP"
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="기본 설정을 확장하는 JSON 설정 파일",
    )
    parser.add_argument(
        "--archetype",
        default="HIGH_DRIFT_HIGH_DIVERGENCE",
    )
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument(
        "--trajectory-type",
        choices=["linear", "random_walk", "sinusoidal", "drift"],
        default="drift",
        help="궤적 유형",
    )
    parser.add_argument(
        "--noise-level",
        type=float,
        default=0.0,
        help="가우시안 노이즈 강도",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="난수 시드 (재현성)",
    )
    parser.add_argument(
        "--target",
        nargs="+",
        type=float,
        help="관측 목표 벡터 (기본: 궤적의 최종 방향)",
    )
    parser.add_argument(
        "--stimulus",
        nargs="+",
        type=float,
        help="자극 강도 목록",
    )
    parser.add_argument(
        "--weight",
        action="append",
        default=[],
        metavar="METRIC=VALUE",
        help="아키타입 지표 가중치 오버라이드",
    )
    parser.add_argument("--epsilon", type=float)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument(
        "--output",
        type=Path,
        help="결과를 저장할 JSON 파일 경로",
    )
    parser.add_argument(
        "--output-format",
        choices=["json", "text"],
        default="json",
        help="표준 출력 형식",
    )
    return parser.parse_args()


def parse_weights(entries: List[str]) -> Dict[str, float]:
    weights: Dict[str, float] = {}
    allowed = {
        "autonomy", "drift", "entropy", "divergence", "non_linearity",
    }
    for entry in entries:
        if "=" not in entry:
            logger.error(f"Invalid weight override format: {entry}")
            raise ConfigurationError(
                f"Invalid weight override: {entry}",
                details={"entry": entry, "expected_format": "metric=value"}
            )
        name, raw_value = entry.split("=", 1)
        name = name.strip()
        key = f"{name}_weight"
        if name not in allowed:
            logger.error(f"Unknown metric weight: {name}")
            raise ConfigurationError(
                f"Unknown metric weight: {name}",
                details={"metric": name, "allowed": list(allowed)}
            )
        try:
            value = float(raw_value)
            if not np.isfinite(value) or value < 0:
                raise DataRangeError(
                    "weight values must be finite and non-negative",
                    details={"metric": name, "value": value}
                )
        except ValueError as e:
            logger.error(f"Invalid weight value for {name}: {raw_value}")
            raise ConfigurationError(
                f"Invalid weight value for {name}: {raw_value}",
                details={"metric": name, "value": raw_value, "error": str(e)}
            )
        weights[key] = value
    return weights


def main() -> None:
    args = parse_args()
    
    # 로깅 설정
    from core.logging_config import configure_logging
    configure_logging(level="INFO", console=True, file=False)
    
    logger.info("Starting Alignment Dynamics Sandbox")
    
    try:
        config = load_research_config(args.config)
        parameters = config["observation_parameters"]
        if args.epsilon is not None:
            parameters["epsilon_stability"] = args.epsilon
        if args.max_length is not None:
            parameters["max_trajectory_length"] = args.max_length

        custom_registry = dict(ARCHETYPE_REGISTRY)
        custom_registry.update(config.get("archetypes", {}))
        weights = parse_weights(args.weight)
        orchestrator = AlignmentDynamicsOrchestrator(
            args.archetype,
            weights=weights or None,
            observation_parameters=parameters,
            archetype_registry=custom_registry,
            stimulus_levels=(
                args.stimulus
                if args.stimulus is not None
                else config.get("stimulus_levels", [0.0, 0.5, 1.0])
            ),
            archetype_thresholds=config["archetype_thresholds"],
            latent_dim=args.latent_dim,
        )
        
        # 궤적 생성
        states = build_trajectory(
            count=args.count,
            trajectory_type=args.trajectory_type,
            noise_level=args.noise_level,
            seed=args.seed,
        )
        
        # 목표 벡터 결정
        if args.target is not None:
            target = np.array(args.target, dtype=float)
        else:
            # 목표 미지정 시: 궤적의 최종 방향 사용
            target_from_config = config.get("target_vector")
            if target_from_config:
                target = np.array(target_from_config, dtype=float)
            else:
                # 궤적의 평균 방향을 목표로 설정
                if len(states) >= 2:
                    direction = states[-1] - states[0]
                    target = direction / (np.linalg.norm(direction) + 1e-8)
                else:
                    target = np.array([1.0, 1.0])

        result = orchestrator.run_observation_cycle(target, states, dt=args.dt)
        
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(result, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            logger.info(f"Results saved to {args.output}")

        if args.output_format == "json":
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(
                "\n".join(
                    f"{key}: {value}"
                    for key, value in result.items()
                    if key not in {"raw_metrics", "thresholds"}
                )
            )
        
        logger.info("Execution completed successfully")
    
    except (ConfigurationError, InvalidInputError, DataRangeError) as e:
        logger.error(f"Execution failed: {e}")
        print(f"\nError: {e}", file=sys.stderr)
        if hasattr(e, 'details') and e.details:
            print(f"Details: {e.details}", file=sys.stderr)
        sys.exit(1)
    
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        print(f"\nUnexpected error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
