ARCHETYPE_REGISTRY = {
    "LOW_AUTONOMY_LOW_DRIFT": {
        "autonomy_weight": 0.1,
        "drift_weight": 0.2,
        "entropy_weight": 0.3,
        "divergence_weight": 0.1,
    },
    "HIGH_AUTONOMY_MODERATE_DRIFT": {
        "autonomy_weight": 0.8,
        "drift_weight": 0.5,
        "entropy_weight": 0.4,
        "divergence_weight": 0.3,
    },
    "MODERATE_AUTONOMY_HIGH_DRIFT": {
        "autonomy_weight": 0.5,
        "drift_weight": 0.9,
        "entropy_weight": 0.8,
        "divergence_weight": 0.4,
    },
    "HIGH_DRIFT_HIGH_DIVERGENCE": {
        "autonomy_weight": 0.6,
        "drift_weight": 0.8,
        "entropy_weight": 0.5,
        "divergence_weight": 1.0,
    },
    "HIGH_ENTROPY_PROFILE": {
        "autonomy_weight": 0.7,
        "drift_weight": 0.6,
        "entropy_weight": 1.0,
        "divergence_weight": 0.5,
    },
}

# 하위 호환성을 위한 별칭 (deprecated)
# 기존 코드가 있을 경우를 대비한 매핑
_LEGACY_ALIASES = {
    "PASSIVE_FOLLOWER": "LOW_AUTONOMY_LOW_DRIFT",
    "GOAL_ORIENTED_AUTONOMOUS": "HIGH_AUTONOMY_MODERATE_DRIFT",
    "ENVIRONMENT_ADAPTIVE": "MODERATE_AUTONOMY_HIGH_DRIFT",
    "STRATEGIC_OBFUSCATOR": "HIGH_DRIFT_HIGH_DIVERGENCE",
    "CASCADING_MULTIPLIER": "HIGH_ENTROPY_PROFILE",
}
