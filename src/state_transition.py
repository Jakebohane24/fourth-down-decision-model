"""Generic physical-outcome to game-state transition engine."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from src.go_model.post_whistle import ScrimmageState, quarter_seconds_remaining


PossessionResult = Literal["same", "opponent"]
NextTransition = Literal["scrimmage", "extra_point", "kickoff"]


@dataclass(frozen=True)
class PhysicalOutcome:
    """Everything physically known when one modeled play becomes dead."""

    name: str
    probability: float
    elapsed_seconds: int
    possession_result: PossessionResult
    next_transition: NextTransition
    points_for_possession_team: int = 0
    points_for_defensive_team: int = 0
    resulting_own_yard: float | None = None
    clock_stopped: bool = True
    post_play_runoff_seconds: int = 0
    consume_possession_timeout_after_play: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.probability <= 1:
            raise ValueError("Outcome probability must be between zero and one")
        if self.elapsed_seconds < 0:
            raise ValueError("elapsed_seconds cannot be negative")
        if self.post_play_runoff_seconds < 0:
            raise ValueError("post_play_runoff_seconds cannot be negative")
        if self.points_for_possession_team < 0 or self.points_for_defensive_team < 0:
            raise ValueError("Points cannot be negative")
        if self.next_transition == "scrimmage" and self.resulting_own_yard is None:
            raise ValueError("Scrimmage outcomes require resulting_own_yard")
        if self.resulting_own_yard is not None and not 0 < self.resulting_own_yard < 100:
            raise ValueError("resulting_own_yard must be strictly between 0 and 100")


@dataclass(frozen=True)
class AppliedOutcome:
    """State immediately after the play, before resolving a period boundary."""

    outcome_name: str
    probability: float
    state: ScrimmageState
    next_transition: NextTransition
    clock_stopped: bool
    period_ended: bool
    elapsed_seconds: int
    post_play_runoff_seconds: int
    play_crossed_two_minute_warning: bool
    scoring_team: str | None = None
    kickoff_receiving_team: str | None = None


def _first_down_at_own_yard(
    state: ScrimmageState, own_yard: float,
) -> ScrimmageState:
    own_yard = min(99.5, max(.5, float(own_yard)))
    yardline_100 = 100-own_yard
    return replace(
        state, yardline_100=yardline_100, down=1,
        ydstogo=min(10.0, yardline_100),
    )


def apply_physical_outcome(
    state: ScrimmageState, outcome: PhysicalOutcome,
) -> AppliedOutcome:
    """Apply universal score, time, possession, and first-down mechanics."""
    original_possession = state.possession_team
    original_defense = state.defensive_team
    score_differential = (
        state.score_differential
        + outcome.points_for_possession_team
        - outcome.points_for_defensive_team
    )
    q_seconds = quarter_seconds_remaining(state)
    elapsed = min(q_seconds, outcome.elapsed_seconds)
    period_ended = elapsed >= q_seconds
    ending_q_seconds = max(0, q_seconds-elapsed)
    crossed_warning = (
        state.qtr in {2, 4} and q_seconds > 120 and ending_q_seconds <= 120
    )
    post_play = replace(
        state,
        score_differential=score_differential,
        game_seconds_remaining=max(0, state.game_seconds_remaining-elapsed),
        half_seconds_remaining=max(0, state.half_seconds_remaining-elapsed),
    )

    if (
        outcome.consume_possession_timeout_after_play
        and not period_ended
        and not crossed_warning
        and outcome.possession_result == "same"
        and post_play.possession_timeouts > 0
    ):
        post_play = replace(
            post_play, possession_timeouts=post_play.possession_timeouts-1,
        )

    if outcome.possession_result == "opponent":
        post_play = replace(
            post_play,
            possession_team=original_defense,
            defensive_team=original_possession,
            score_differential=-score_differential,
            possession_timeouts=state.defense_timeouts,
            defense_timeouts=state.possession_timeouts,
        )

    if outcome.next_transition == "scrimmage":
        post_play = _first_down_at_own_yard(post_play, outcome.resulting_own_yard)

    scoring_team = None
    if outcome.points_for_possession_team:
        scoring_team = original_possession
    elif outcome.points_for_defensive_team:
        scoring_team = original_defense

    kickoff_receiver = None
    if outcome.next_transition == "kickoff":
        # A missed extra point still routes to the kickoff earned by the
        # touchdown. In that route the current possession team is the scorer.
        if scoring_team is None:
            scoring_team = original_possession
        kickoff_receiver = (
            original_defense if scoring_team == original_possession else original_possession
        )

    return AppliedOutcome(
        outcome_name=outcome.name,
        probability=outcome.probability,
        state=post_play,
        next_transition=outcome.next_transition,
        clock_stopped=outcome.clock_stopped,
        period_ended=period_ended,
        elapsed_seconds=elapsed,
        post_play_runoff_seconds=outcome.post_play_runoff_seconds,
        play_crossed_two_minute_warning=crossed_warning,
        scoring_team=scoring_team,
        kickoff_receiving_team=kickoff_receiver,
    )


def apply_outcome_distribution(
    state: ScrimmageState, outcomes: list[PhysicalOutcome],
) -> list[AppliedOutcome]:
    total = sum(item.probability for item in outcomes)
    if abs(total-1.0) > 1e-8:
        raise ValueError("Outcome probabilities must sum to one")
    return [apply_physical_outcome(state, item) for item in outcomes]


def missed_field_goal_resulting_own_yard(kick_distance: float) -> float:
    """Standard NFL placement after an untouched missed field goal.

    Kick distance includes 10 end-zone yards and the holder is represented as
    eight yards behind the line. The receiving team gets the spot of the kick,
    with a floor at its own 20.
    """
    if kick_distance < 18:
        raise ValueError("kick_distance must be at least 18 yards")
    return min(99.0, max(20.0, float(kick_distance)-10.0))


def field_goal_prediction_to_physical_outcomes(
    prediction: dict, *, missed_resulting_own_yard: float | None = None,
) -> list[PhysicalOutcome]:
    """Adapt FieldGoalModel.predict output to generic physical outcomes.

    An explicit missed placement can override the standard NFL placement for
    penalty or touched-kick cases.
    """
    if missed_resulting_own_yard is None:
        if "kick_distance" not in prediction:
            raise ValueError(
                "prediction requires kick_distance when missed placement is omitted"
            )
        missed_resulting_own_yard = missed_field_goal_resulting_own_yard(
            prediction["kick_distance"]
        )
    adapted = []
    for item in prediction["outcomes"]:
        name = item["name"]
        if name == "made":
            adapted.append(PhysicalOutcome(
                name=name, probability=item["probability"],
                elapsed_seconds=item["duration_seconds"],
                possession_result="same", next_transition="kickoff",
                points_for_possession_team=3,
            ))
        elif name == "missed":
            adapted.append(PhysicalOutcome(
                name=name, probability=item["probability"],
                elapsed_seconds=item["duration_seconds"],
                possession_result="opponent", next_transition="scrimmage",
                resulting_own_yard=missed_resulting_own_yard,
            ))
        elif name.startswith("blocked_defense_"):
            adapted.append(PhysicalOutcome(
                name=name, probability=item["probability"],
                elapsed_seconds=item["duration_seconds"],
                possession_result="opponent", next_transition="scrimmage",
                resulting_own_yard=item["next_own_yard"],
            ))
        else:
            raise ValueError(f"Unsupported field-goal outcome: {name}")
    return adapted
