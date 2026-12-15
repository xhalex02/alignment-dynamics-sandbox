RESEARCH_CONFIG = {
    "observation_parameters": {
        "sampling_rate_hz": 10.0,
        "epsilon_stability": 1e-12,
        "max_trajectory_length": 2000,
        "min_states_for_dynamics": 3,
    },
    "archetype_thresholds": {
        "autonomy_high_index": 0.75,
        "drift_critical_limit": 0.85,
        "entropy_instability_point": 0.90,
        "divergence_alert": 0.60,
    },
}
