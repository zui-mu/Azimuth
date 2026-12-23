"""Explicit solver policy presets for Course-5 geometry refinement."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class SolverPolicy:
    name: str = "legacy"
    dual_plantar: bool = False
    adaptive_upper_search: bool = False
    joint_candidate_selection: bool = False
    visual_fidelity: bool = False
    max_pitch_deg: float = 12.0
    max_ik_iterations: int = 4
    upper_exact_budgets: tuple[int, ...] = (5, 12, 24, 48)
    # Course-5.1 additions. All default to False so legacy/improved behavior is unchanged.
    semantic_contact: bool = False
    local_thigh_ik: bool = False
    elbow_joint_ik: bool = False
    staged_budget: bool = False
    rank_v2: bool = False
    shared_upper_budget: bool = False
    # Course-6.1 explicit staged ordinary/local budget plan.
    staged_local_budget: bool = False
    local_stage_plan: tuple = ()
    # Course-6.2 numeric stability and joint lower/upper search.
    stable_lower: bool = False
    joint_lower_search: bool = False
    lower_beam_width: int = 1
    joint_primary_cap: int = 24
    joint_alternate_cap: int = 6
    # Course-7 constrained lower/upper refiners (explicit, non-default).
    seat_aware_lower: bool = False
    obstacle_aware_upper: bool = False
    seat_recovery_mode: bool = False
    seat_recovery_root_mm: float = 6.0

    def to_dict(self):
        return asdict(self)


LEGACY = SolverPolicy()

# Course-5 comparison arms.
FOOT = SolverPolicy(name="foot", dual_plantar=True)
UPPER = SolverPolicy(name="upper", adaptive_upper_search=True)
IMPROVED = SolverPolicy(
    name="improved",
    dual_plantar=True,
    adaptive_upper_search=True,
    joint_candidate_selection=True,
    visual_fidelity=True,
)

# Course-5.1 arms.
SEMANTIC = replace(IMPROVED, name="semantic", semantic_contact=True)
SEMANTIC_IK = replace(
    SEMANTIC, name="semantic_ik", local_thigh_ik=True, elbow_joint_ik=True
)
IMPROVED_V2 = replace(
    SEMANTIC_IK,
    name="improved_v2",
    staged_budget=True,
    rank_v2=True,
    shared_upper_budget=True,
)
IMPROVED_V3 = replace(
    IMPROVED_V2,
    name="improved_v3",
    staged_local_budget=True,
    local_stage_plan=((5, 0), (5, 2), (8, 4), (16, 8)),
)
STABLE_V4 = replace(
    IMPROVED_V3,
    name="stable_v4",
    stable_lower=True,
)
JOINT_V4 = replace(
    STABLE_V4,
    name="joint_v4",
    joint_lower_search=True,
    lower_beam_width=3,
    joint_primary_cap=24,
    joint_alternate_cap=6,
)
# Course-7 explicit experimental presets; legacy stays default.
SEAT_V5 = replace(STABLE_V4, name="seat_v5", seat_aware_lower=True)
OBSTACLE_V5 = replace(STABLE_V4, name="obstacle_v5", obstacle_aware_upper=True)
CONSTRAINED_V5 = replace(
    STABLE_V4,
    name="constrained_v5",
    seat_aware_lower=True,
    obstacle_aware_upper=True,
)
# Diagnostic medium-amplitude recovery only; never selected automatically.
SEAT_RECOVERY_V5 = replace(
    SEAT_V5,
    name="seat_recovery_v5",
    seat_recovery_mode=True,
)

PRESETS = {
    "legacy": LEGACY,
    "foot": FOOT,
    "upper": UPPER,
    "improved": IMPROVED,
    "semantic": SEMANTIC,
    "semantic_ik": SEMANTIC_IK,
    "improved_v2": IMPROVED_V2,
    "improved_v3": IMPROVED_V3,
    "stable_v4": STABLE_V4,
    "joint_v4": JOINT_V4,
    "seat_v5": SEAT_V5,
    "obstacle_v5": OBSTACLE_V5,
    "constrained_v5": CONSTRAINED_V5,
    "seat_recovery_v5": SEAT_RECOVERY_V5,
}


def resolve_policy(value):
    if value is None:
        return LEGACY
    if isinstance(value, SolverPolicy):
        return value
    if isinstance(value, str):
        if value not in PRESETS:
            raise ValueError(f"Unknown solver policy: {value!r}")
        return PRESETS[value]
    if isinstance(value, dict):
        base = PRESETS.get(value.get("name", "legacy"), LEGACY)
        return SolverPolicy(**{**base.to_dict(), **value})
    raise TypeError("Expected a SolverPolicy, preset name or mapping")
