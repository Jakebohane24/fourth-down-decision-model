"""Representative game-clock durations for field-goal outcomes."""

from __future__ import annotations


BLOCK_DURATION_SECONDS = {
    "blocked_defense_nonpositive": 5,
    "blocked_defense_gain_1_10": 6,
    "blocked_defense_gain_11_20": 7,
    "blocked_defense_gain_21_40": 10,
    "blocked_defense_gain_41_plus": 11,
}


def field_goal_duration_seconds(
    outcome: str, *, kick_distance: float | None = None,
) -> int:
    """Return the V1 representative snap-to-dead-ball game-clock duration."""
    if outcome == "made":
        if kick_distance is None:
            raise ValueError("kick_distance is required for a made field goal")
        return 4 if kick_distance < 50 else 5
    if outcome == "missed":
        return 5
    if outcome in BLOCK_DURATION_SECONDS:
        return BLOCK_DURATION_SECONDS[outcome]
    raise ValueError(f"Unknown field-goal outcome: {outcome}")


def capped_field_goal_duration_seconds(
    outcome: str, *, quarter_seconds_remaining: int,
    kick_distance: float | None = None,
) -> int:
    """Cap representative duration when the kick reaches a period boundary."""
    if quarter_seconds_remaining < 0:
        raise ValueError("quarter_seconds_remaining cannot be negative")
    return min(
        quarter_seconds_remaining,
        field_goal_duration_seconds(outcome, kick_distance=kick_distance),
    )
