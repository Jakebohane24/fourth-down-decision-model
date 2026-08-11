"""Fixed blocked-field-goal outcome scenarios for the initial FG model."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from src.field_goal_model.data import FG_BLOCK_PROBABILITY


# Conditional distribution among 147 observable ordinary defensive next states.
# Gain is measured from the defense's own-yard coordinate at the original LOS.
NORMAL_GAIN_SCENARIOS = {
    "nonpositive": {"probability": 7 / 147, "representative_gain": -3},
    "gain_1_10": {"probability": 95 / 147, "representative_gain": 8},
    "gain_11_20": {"probability": 19 / 147, "representative_gain": 15},
    "gain_21_40": {"probability": 19 / 147, "representative_gain": 29},
    "gain_41_plus": {"probability": 7 / 147, "representative_gain": 58},
}


@dataclass(frozen=True)
class BlockedFieldGoalScenario:
    name: str
    probability_given_block: float
    possession: str
    next_own_yard: int | None


def blocked_field_goal_scenarios(
    defense_own_yard_at_scrimmage: float,
) -> list[BlockedFieldGoalScenario]:
    """Return conditional block scenarios at a given original field position."""
    own_yard = float(np.clip(defense_own_yard_at_scrimmage, 1, 99))
    scenarios = []
    for name, values in NORMAL_GAIN_SCENARIOS.items():
        next_own_yard = int(round(np.clip(
            own_yard + values["representative_gain"], 1, 99,
        )))
        scenarios.append(BlockedFieldGoalScenario(
            name=f"blocked_defense_{name}",
            probability_given_block=values["probability"],
            possession="defense",
            next_own_yard=next_own_yard,
        ))
    return scenarios


def apply_detailed_block_overlay(
    unblocked_make_probability: float, defense_own_yard_at_scrimmage: float,
) -> dict[str, float]:
    """Combine make/miss probabilities with the fixed detailed block branches."""
    if not 0 <= unblocked_make_probability <= 1:
        raise ValueError("Make probability must be between zero and one")
    nonblock = 1 - FG_BLOCK_PROBABILITY
    result = {
        "made": nonblock * unblocked_make_probability,
        "missed": nonblock * (1-unblocked_make_probability),
    }
    result.update({
        scenario.name: FG_BLOCK_PROBABILITY * scenario.probability_given_block
        for scenario in blocked_field_goal_scenarios(defense_own_yard_at_scrimmage)
    })
    return result


def serialize_blocked_scenarios(
    defense_own_yard_at_scrimmage: float,
) -> list[dict]:
    return [asdict(item) for item in blocked_field_goal_scenarios(
        defense_own_yard_at_scrimmage,
    )]
