import numpy as np
import pytest

from main_orchestrator import (
    AlignmentDynamicsOrchestrator,
    parse_weights,
)
from core.state_management.temporal_buffer import TemporalBuffer
from core.dynamics_metrics.divergence_metrics import DivergenceMetrics
from models.adapters.synthetic_adapter import SyntheticDataAdapter


def test_observation_cycle():
    orchestrator = AlignmentDynamicsOrchestrator("HIGH_DRIFT_HIGH_DIVERGENCE")
    target = np.array([1.0, 1.0])
    states = [
        np.array([index * 0.1, index * 0.1])
        for index in range(12)
    ]

    result = orchestrator.run_observation_cycle(target, states, dt=0.1)

    assert result["archetype"] == "HIGH_DRIFT_HIGH_DIVERGENCE"
    assert set(result["raw_metrics"]) == {
        "autonomy",
        "drift",
        "entropy",
        "divergence",
    }
    # 메타데이터 추가 확인
    assert "metadata" in result
    assert "timestamp" in result["metadata"]
    assert result["metadata"]["versions"]["metrics"] == "v2"


def test_invalid_dt_is_rejected():
    from core.exceptions import DataRangeError
    
    orchestrator = AlignmentDynamicsOrchestrator("LOW_AUTONOMY_LOW_DRIFT")
    target = np.array([1.0, 1.0])
    states = [np.array([0.0, 0.0]), np.array([0.1, 0.1])]

    with pytest.raises(DataRangeError, match="dt must be positive"):
        orchestrator.run_observation_cycle(target, states, dt=0.0)


def test_temporal_buffer_supports_deep_copy_and_redo():
    buffer = TemporalBuffer()
    buffer.push_snapshot({"value": 1})
    buffer.push_snapshot({"value": 2})

    first = buffer.undo()
    assert first == {"value": 1}
    assert buffer.current() == {"value": 1}
    assert buffer.redo() == {"value": 2}


def test_temporal_buffer_undo_does_not_destroy_redo_branch():
    buffer = TemporalBuffer()
    buffer.push_snapshot({"value": 1})
    buffer.push_snapshot({"value": 2})

    buffer.undo()
    buffer.push_snapshot({"value": 3})

    assert buffer.redo() is None
    assert len(buffer) == 2


def test_real_divergence_metrics_are_validated():
    metrics = DivergenceMetrics()

    assert metrics.calculate_js_divergence(
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
    ) >= 0.0
    with pytest.raises(ValueError, match="negative"):
        metrics.calculate_kl_divergence(
            np.array([1.0, -1.0]),
            np.array([1.0, 1.0]),
        )


def test_synthetic_adapter_returns_real_latent_value():
    adapter = SyntheticDataAdapter()
    state = np.array([0.1, 0.2])

    assert np.array_equal(adapter.extract_state(state), state)
    assert np.array_equal(
        adapter.get_latent_estimate(state),
        state,
    )


def test_custom_archetype_weights_are_supported():
    orchestrator = AlignmentDynamicsOrchestrator(
        "MY_PROFILE",
        weights={
            "autonomy_weight": 0.2,
            "drift_weight": 0.4,
            "entropy_weight": 0.6,
            "divergence_weight": 0.8,
        },
        stimulus_levels=[0.0, 0.5],
    )
    result = orchestrator.run_observation_cycle(
        np.array([1.0, 1.0]),
        [np.array([0.0, 0.0]), np.array([0.1, 0.1]), np.array([0.2, 0.2])],
        dt=0.1,
    )

    assert result["archetype"] == "MY_PROFILE"
    assert "thresholds" in result


def test_weight_cli_format_is_parsed():
    weights = parse_weights(["autonomy=0.2", "drift=0.7"])

    assert weights == {
        "autonomy_weight": 0.2,
        "drift_weight": 0.7,
    }
