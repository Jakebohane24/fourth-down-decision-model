"""Construct zero-runoff WP states from representative go outcomes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal


Outcome = Literal["failed", "converted_non_touchdown"]


@dataclass(frozen=True)
class ScrimmageState:
    possession_team: str
    defensive_team: str
    home_team: str
    yardline_100: float
    down: int
    ydstogo: float
    score_differential: int
    qtr: int
    game_seconds_remaining: int
    half_seconds_remaining: int
    possession_timeouts: int
    defense_timeouts: int

    @property
    def home_possession(self) -> int:
        return int(self.possession_team == self.home_team)

    @property
    def goal_to_go(self) -> int:
        return int(self.yardline_100 <= 10)


@dataclass(frozen=True)
class WeightedWPState:
    state: ScrimmageState
    probability: float = 1.0
    # The WP model predicts the possession team's chance. When the decision
    # team is defending, convert it back with 1 - WP.
    complement_for_decision_team: bool = False


@dataclass(frozen=True)
class PostWhistleResult:
    kind: Literal["scrimmage", "terminal", "overtime_mixture"]
    states: tuple[WeightedWPState, ...] = ()
    terminal_wp: float | None = None


def quarter_seconds_remaining(state: ScrimmageState) -> int:
    if state.qtr <= 4:
        return max(0, state.game_seconds_remaining - (4 - state.qtr) * 900)
    return max(0, state.game_seconds_remaining)


def _first_down(state: ScrimmageState, yardline_100: float) -> ScrimmageState:
    yardline = min(99.0, max(0.5, yardline_100))
    return replace(
        state,
        yardline_100=yardline,
        down=1,
        ydstogo=min(10.0, yardline),
    )


def _apply_outcome(
    state: ScrimmageState, outcome: Outcome, representative_yards: float
) -> ScrimmageState:
    offense_yardline = min(99.0, max(0.5, state.yardline_100 - representative_yards))
    if outcome == "converted_non_touchdown":
        return _first_down(state, offense_yardline)
    if outcome != "failed":
        raise ValueError(f"Unsupported post-whistle outcome: {outcome}")
    return _first_down(
        replace(
            state,
            possession_team=state.defensive_team,
            defensive_team=state.possession_team,
            score_differential=-state.score_differential,
            possession_timeouts=state.defense_timeouts,
            defense_timeouts=state.possession_timeouts,
        ),
        100.0 - offense_yardline,
    )


def _kickoff_state(
    state: ScrimmageState,
    receiving_team: str,
    *,
    qtr: int,
    game_seconds: int,
    half_seconds: int,
    timeouts: int,
) -> ScrimmageState:
    if receiving_team not in {state.possession_team, state.defensive_team}:
        raise ValueError("Receiving team must be one of the two teams")
    receiver_had_ball = receiving_team == state.possession_team
    return ScrimmageState(
        possession_team=receiving_team,
        defensive_team=(
            state.defensive_team if receiver_had_ball else state.possession_team
        ),
        home_team=state.home_team,
        yardline_100=70.0,
        down=1,
        ydstogo=10.0,
        score_differential=(
            state.score_differential if receiver_had_ball else -state.score_differential
        ),
        qtr=qtr,
        game_seconds_remaining=game_seconds,
        half_seconds_remaining=half_seconds,
        possession_timeouts=timeouts,
        defense_timeouts=timeouts,
    )


def build_zero_runoff_states(
    state: ScrimmageState,
    *,
    outcome: Outcome,
    representative_yards: float,
    representative_play_seconds: float,
    second_half_receiving_team: str,
    overtime_seconds: int = 600,
    overtime_timeouts: int = 2,
) -> PostWhistleResult:
    """Return WP-ready state(s) immediately after a representative play.

    Two-minute-warning and between-play runoff rules intentionally do not live
    here. Kickoffs are represented by first-and-10 at the receiving team's own
    30 with no kickoff clock consumption.
    """
    if representative_play_seconds < 0:
        raise ValueError("representative_play_seconds cannot be negative")
    decision_team = state.possession_team
    post_play = _apply_outcome(state, outcome, representative_yards)
    q_seconds = quarter_seconds_remaining(state)
    consumes_period = representative_play_seconds >= q_seconds

    if not consumes_period:
        elapsed = min(q_seconds, max(0, round(representative_play_seconds)))
        return PostWhistleResult(
            kind="scrimmage",
            states=(WeightedWPState(replace(
                post_play,
                game_seconds_remaining=max(0, state.game_seconds_remaining - elapsed),
                half_seconds_remaining=max(0, state.half_seconds_remaining - elapsed),
            )),),
        )

    if state.qtr == 1:
        next_state = replace(
            post_play, qtr=2, game_seconds_remaining=2700,
            half_seconds_remaining=900,
        )
        return PostWhistleResult(kind="scrimmage", states=(WeightedWPState(next_state),))
    if state.qtr == 3:
        next_state = replace(
            post_play, qtr=4, game_seconds_remaining=900,
            half_seconds_remaining=900,
        )
        return PostWhistleResult(kind="scrimmage", states=(WeightedWPState(next_state),))
    if state.qtr == 2:
        next_state = _kickoff_state(
            post_play,
            second_half_receiving_team,
            qtr=3,
            game_seconds=1800,
            half_seconds=1800,
            timeouts=3,
        )
        return PostWhistleResult(kind="scrimmage", states=(WeightedWPState(
            next_state,
            complement_for_decision_team=next_state.possession_team != decision_team,
        ),))
    if state.qtr == 4:
        # Score is unchanged on the supported non-touchdown outcomes.
        decision_score_diff = (
            post_play.score_differential
            if post_play.possession_team == decision_team
            else -post_play.score_differential
        )
        if decision_score_diff != 0:
            return PostWhistleResult(
                kind="terminal", terminal_wp=float(decision_score_diff > 0)
            )
        receiving = _kickoff_state(
            post_play,
            decision_team,
            qtr=5,
            game_seconds=overtime_seconds,
            half_seconds=overtime_seconds,
            timeouts=overtime_timeouts,
        )
        defending = _kickoff_state(
            post_play,
            post_play.defensive_team if post_play.possession_team == decision_team
            else post_play.possession_team,
            qtr=5,
            game_seconds=overtime_seconds,
            half_seconds=overtime_seconds,
            timeouts=overtime_timeouts,
        )
        return PostWhistleResult(
            kind="overtime_mixture",
            states=(
                WeightedWPState(receiving, 0.5, False),
                WeightedWPState(defending, 0.5, True),
            ),
        )
    raise ValueError("Overtime period-ending transitions are not implemented")


def build_quick_runoff_states(
    state: ScrimmageState,
    *,
    outcome: Outcome,
    representative_yards: float,
    representative_play_seconds: float,
    second_half_receiving_team: str,
    quick_runoff_seconds: int = 15,
    overtime_seconds: int = 600,
    overtime_timeouts: int = 2,
) -> PostWhistleResult:
    """Construct the next state after a fixed quick post-whistle runoff.

    Failed fourth downs have no runoff because possession changes. If a
    successful play itself ends a period, the intermission also prevents any
    runoff in the new period. Between-play runoff that reaches the two-minute
    warning in Q2 or Q4 is capped at exactly 2:00.
    """
    if quick_runoff_seconds < 0:
        raise ValueError("quick_runoff_seconds cannot be negative")
    whistle_result = build_zero_runoff_states(
        state,
        outcome=outcome,
        representative_yards=representative_yards,
        representative_play_seconds=representative_play_seconds,
        second_half_receiving_team=second_half_receiving_team,
        overtime_seconds=overtime_seconds,
        overtime_timeouts=overtime_timeouts,
    )
    if outcome == "failed" or whistle_result.kind != "scrimmage":
        return whistle_result
    # If the physical play exhausted the period, zero-runoff construction has
    # already advanced to the new period; do not consume time there.
    if representative_play_seconds >= quarter_seconds_remaining(state):
        return whistle_result

    whistle = whistle_result.states[0].state
    start_q_seconds = quarter_seconds_remaining(state)
    q_seconds = quarter_seconds_remaining(whistle)
    play_crossed_warning = (
        state.qtr in {2, 4}
        and start_q_seconds > 120
        and q_seconds <= 120
    )
    if play_crossed_warning:
        # The warning is taken after the play at the actual dead-ball clock. It
        # neither restores 2:00 nor permits post-whistle runoff.
        return whistle_result
    crosses_warning = (
        whistle.qtr in {2, 4}
        and q_seconds > 120
        and q_seconds - quick_runoff_seconds <= 120
    )
    if crosses_warning:
        elapsed = q_seconds - 120
        warning_state = replace(
            whistle,
            game_seconds_remaining=whistle.game_seconds_remaining - elapsed,
            half_seconds_remaining=whistle.half_seconds_remaining - elapsed,
        )
        return PostWhistleResult(
            kind="scrimmage", states=(WeightedWPState(warning_state),)
        )

    # Reuse the tested period-ending transitions. A zero-yard conversion leaves
    # the already-created first-down field state unchanged.
    return build_zero_runoff_states(
        whistle,
        outcome="converted_non_touchdown",
        representative_yards=0,
        representative_play_seconds=quick_runoff_seconds,
        second_half_receiving_team=second_half_receiving_team,
        overtime_seconds=overtime_seconds,
        overtime_timeouts=overtime_timeouts,
    )


def build_long_runoff_states(
    state: ScrimmageState,
    *,
    outcome: Outcome,
    representative_yards: float,
    representative_play_seconds: float,
    second_half_receiving_team: str,
    long_runoff_seconds: int = 35,
    overtime_seconds: int = 600,
    overtime_timeouts: int = 2,
) -> PostWhistleResult:
    """Construct the no-timeout state under a fixed slow 35-second runoff."""
    return build_quick_runoff_states(
        state,
        outcome=outcome,
        representative_yards=representative_yards,
        representative_play_seconds=representative_play_seconds,
        second_half_receiving_team=second_half_receiving_team,
        quick_runoff_seconds=long_runoff_seconds,
        overtime_seconds=overtime_seconds,
        overtime_timeouts=overtime_timeouts,
    )


def build_timeout_states(
    state: ScrimmageState,
    *,
    outcome: Outcome,
    representative_yards: float,
    representative_play_seconds: float,
    second_half_receiving_team: str,
    timeout_runoff_seconds: int = 1,
    overtime_seconds: int = 600,
    overtime_timeouts: int = 2,
) -> PostWhistleResult:
    """Construct the state when the converting offense calls timeout.

    No timeout is charged when a failed attempt, period ending, or two-minute
    warning already stops the clock. Otherwise one possession-team timeout is
    consumed after the configured one-second recognition delay.
    """
    whistle_result = build_zero_runoff_states(
        state,
        outcome=outcome,
        representative_yards=representative_yards,
        representative_play_seconds=representative_play_seconds,
        second_half_receiving_team=second_half_receiving_team,
        overtime_seconds=overtime_seconds,
        overtime_timeouts=overtime_timeouts,
    )
    if outcome == "failed" or whistle_result.kind != "scrimmage":
        return whistle_result
    start_q_seconds = quarter_seconds_remaining(state)
    if representative_play_seconds >= start_q_seconds:
        return whistle_result
    whistle = whistle_result.states[0].state
    whistle_q_seconds = quarter_seconds_remaining(whistle)
    play_crossed_warning = (
        state.qtr in {2, 4}
        and start_q_seconds > 120
        and whistle_q_seconds <= 120
    )
    runoff_reaches_warning = (
        whistle.qtr in {2, 4}
        and whistle_q_seconds > 120
        and whistle_q_seconds - timeout_runoff_seconds <= 120
    )
    runoff_reaches_period_end = timeout_runoff_seconds >= whistle_q_seconds
    result = build_quick_runoff_states(
        state,
        outcome=outcome,
        representative_yards=representative_yards,
        representative_play_seconds=representative_play_seconds,
        second_half_receiving_team=second_half_receiving_team,
        quick_runoff_seconds=timeout_runoff_seconds,
        overtime_seconds=overtime_seconds,
        overtime_timeouts=overtime_timeouts,
    )
    if play_crossed_warning or runoff_reaches_warning or runoff_reaches_period_end:
        return result
    if state.possession_timeouts <= 0:
        raise ValueError("Possession team has no timeout available")
    return PostWhistleResult(
        kind=result.kind,
        terminal_wp=result.terminal_wp,
        states=tuple(
            replace(
                branch,
                state=replace(
                    branch.state,
                    possession_timeouts=branch.state.possession_timeouts - 1,
                ),
            )
            for branch in result.states
        ),
    )
