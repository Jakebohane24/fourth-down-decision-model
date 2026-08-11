"""Resolve branching physical outcomes into WP-ready leaf states."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from typing import Callable, Literal

from src.go_model.post_whistle import ScrimmageState, quarter_seconds_remaining
from src.state_transition import (
    AppliedOutcome, PhysicalOutcome, apply_physical_outcome,
)


XP_MADE_PROBABILITY = .9577
XP_MISSED_PROBABILITY = .0423

# Standard 2025 dynamic kickoffs. The 21 unclassified plays are redistributed
# by normalizing the 2,854 classified standard kickoffs.
KICKOFF_COUNTS = {
    "touchback": 611,
    "boundary_or_landing_zone_placement": 83,
    "receiving_turnover": 15,
    "return_own_1_20": 227,
    "return_own_21_25": 344,
    "return_own_26_30": 735,
    "return_own_31_35": 537,
    "return_own_36_50": 250,
    "return_opponent_half": 45,
    "return_touchdown": 7,
}


@dataclass(frozen=True)
class ResolutionNode:
    state: ScrimmageState
    route: Literal["scrimmage", "extra_point", "kickoff"]
    probability: float
    period_ended: bool
    kickoff_receiving_team: str | None = None
    post_play_runoff_seconds: int = 0
    play_crossed_two_minute_warning: bool = False
    previous_kickoff_was_touchdown: bool = False
    depth: int = 0


@dataclass(frozen=True)
class ResolvedLeaf:
    kind: Literal["scrimmage", "terminal"]
    probability: float
    state: ScrimmageState | None = None
    terminal_wp: float | None = None


def extra_point_outcomes() -> list[PhysicalOutcome]:
    return [
        PhysicalOutcome(
            name="extra_point_made", probability=XP_MADE_PROBABILITY,
            elapsed_seconds=0, possession_result="same",
            next_transition="kickoff", points_for_possession_team=1,
        ),
        PhysicalOutcome(
            name="extra_point_missed", probability=XP_MISSED_PROBABILITY,
            elapsed_seconds=0, possession_result="same",
            next_transition="kickoff",
        ),
    ]


def kickoff_outcomes(*, allow_return_touchdown: bool = True) -> list[PhysicalOutcome]:
    counts = dict(KICKOFF_COUNTS)
    if not allow_return_touchdown:
        counts.pop("return_touchdown")
    total = sum(counts.values())
    specifications = {
        "touchback": ("same", "scrimmage", 35, 0, 0),
        "boundary_or_landing_zone_placement": ("same", "scrimmage", 40, 0, 0),
        "receiving_turnover": ("opponent", "scrimmage", 74, 6, 0),
        "return_own_1_20": ("same", "scrimmage", 17, 6, 0),
        "return_own_21_25": ("same", "scrimmage", 24, 5, 0),
        "return_own_26_30": ("same", "scrimmage", 28, 5, 0),
        "return_own_31_35": ("same", "scrimmage", 32, 6, 0),
        "return_own_36_50": ("same", "scrimmage", 39, 6, 0),
        "return_opponent_half": ("same", "scrimmage", 56, 9, 0),
        "return_touchdown": ("same", "extra_point", None, 13, 6),
    }
    outcomes = []
    for name, count in counts.items():
        possession, route, own_yard, elapsed, points = specifications[name]
        outcomes.append(PhysicalOutcome(
            name=name, probability=count/total, elapsed_seconds=elapsed,
            possession_result=possession, next_transition=route,
            resulting_own_yard=own_yard, points_for_possession_team=points,
        ))
    return outcomes


def _orient_to_team(state: ScrimmageState, team: str) -> ScrimmageState:
    if team == state.possession_team:
        return state
    if team != state.defensive_team:
        raise ValueError("Team must be one of the teams in the state")
    return replace(
        state, possession_team=state.defensive_team,
        defensive_team=state.possession_team,
        score_differential=-state.score_differential,
        possession_timeouts=state.defense_timeouts,
        defense_timeouts=state.possession_timeouts,
    )


def _with_clock_elapsed(state: ScrimmageState, seconds: int) -> ScrimmageState:
    return replace(
        state,
        game_seconds_remaining=max(0, state.game_seconds_remaining-seconds),
        half_seconds_remaining=max(0, state.half_seconds_remaining-seconds),
    )


def _apply_long_runoff(node: ResolutionNode) -> ResolutionNode:
    if node.post_play_runoff_seconds <= 0 or node.play_crossed_two_minute_warning:
        return replace(node, post_play_runoff_seconds=0)
    q_seconds = quarter_seconds_remaining(node.state)
    runoff = min(node.post_play_runoff_seconds, q_seconds)
    if node.state.qtr in {2, 4} and q_seconds > 120 and q_seconds-runoff < 120:
        runoff = q_seconds-120
    updated = _with_clock_elapsed(node.state, runoff)
    return replace(
        node, state=updated, period_ended=runoff >= q_seconds,
        post_play_runoff_seconds=0,
    )


def _advance_nonterminal_period(state: ScrimmageState) -> ScrimmageState:
    if state.qtr == 1:
        return replace(state, qtr=2, game_seconds_remaining=2700, half_seconds_remaining=900)
    if state.qtr == 3:
        return replace(state, qtr=4, game_seconds_remaining=900, half_seconds_remaining=900)
    raise ValueError("Only Q1 and Q3 advance directly to another scrimmage period")


def _original_team_score_differential(state: ScrimmageState, original_team: str) -> int:
    if original_team == state.possession_team:
        return state.score_differential
    if original_team == state.defensive_team:
        return -state.score_differential
    raise ValueError("Original team must be present in every state")


def _node_from_applied(
    applied: AppliedOutcome, parent: ResolutionNode, *, probability: float,
    previous_kickoff_was_touchdown: bool | None = None,
) -> ResolutionNode:
    return ResolutionNode(
        state=applied.state, route=applied.next_transition,
        probability=probability, period_ended=applied.period_ended,
        kickoff_receiving_team=applied.kickoff_receiving_team,
        post_play_runoff_seconds=applied.post_play_runoff_seconds,
        play_crossed_two_minute_warning=applied.play_crossed_two_minute_warning,
        previous_kickoff_was_touchdown=(
            parent.previous_kickoff_was_touchdown
            if previous_kickoff_was_touchdown is None
            else previous_kickoff_was_touchdown
        ),
        depth=parent.depth+1,
    )


def resolve_outcomes(
    state: ScrimmageState, outcomes: list[PhysicalOutcome], *,
    opening_kicking_team: str, max_depth: int = 12,
    stop_at_halftime: bool = False,
) -> list[ResolvedLeaf]:
    """Expand all branches until scrimmage or regulation-terminal leaves."""
    if opening_kicking_team not in {state.possession_team, state.defensive_team}:
        raise ValueError("opening_kicking_team must be one of the two teams")
    if abs(sum(item.probability for item in outcomes)-1) > 1e-8:
        raise ValueError("Root outcome probabilities must sum to one")
    original_team = state.possession_team
    root = ResolutionNode(state, "scrimmage", 1.0, False)
    queue = deque()
    for outcome in outcomes:
        applied = apply_physical_outcome(state, outcome)
        queue.append(_node_from_applied(
            applied, root, probability=outcome.probability,
        ))
    leaves = []

    while queue:
        node = queue.popleft()
        if node.depth > max_depth:
            raise RuntimeError("Transition resolution exceeded max_depth")

        # A touchdown always receives its XP before any period-ending rule.
        if node.route == "extra_point":
            for outcome in extra_point_outcomes():
                applied = apply_physical_outcome(node.state, outcome)
                queue.append(_node_from_applied(
                    applied, node,
                    probability=node.probability*outcome.probability,
                ))
            continue

        if node.period_ended:
            if node.state.qtr in {1, 3}:
                queue.append(replace(
                    node, state=_advance_nonterminal_period(node.state),
                    period_ended=False, depth=node.depth+1,
                ))
                continue
            if node.state.qtr == 2:
                if stop_at_halftime:
                    leaves.append(ResolvedLeaf(
                        kind="scrimmage", probability=node.probability,
                        state=node.state,
                    ))
                    continue
                halftime = ScrimmageState(
                    possession_team=opening_kicking_team,
                    defensive_team=(
                        node.state.defensive_team
                        if opening_kicking_team == node.state.possession_team
                        else node.state.possession_team
                    ),
                    home_team=node.state.home_team, yardline_100=65,
                    down=1, ydstogo=10,
                    score_differential=_original_team_score_differential(
                        node.state, opening_kicking_team,
                    ),
                    qtr=3, game_seconds_remaining=1800,
                    half_seconds_remaining=1800,
                    possession_timeouts=3, defense_timeouts=3,
                )
                queue.append(ResolutionNode(
                    state=halftime, route="kickoff", probability=node.probability,
                    period_ended=False, kickoff_receiving_team=opening_kicking_team,
                    previous_kickoff_was_touchdown=False, depth=node.depth+1,
                ))
                continue
            if node.state.qtr == 4:
                differential = _original_team_score_differential(node.state, original_team)
                terminal_wp = 1.0 if differential > 0 else 0.0 if differential < 0 else .5
                leaves.append(ResolvedLeaf(
                    kind="terminal", probability=node.probability,
                    terminal_wp=terminal_wp,
                ))
                continue
            raise ValueError("Overtime period resolution is not part of V1")

        if node.route == "kickoff":
            receiver = node.kickoff_receiving_team
            if receiver is None:
                raise ValueError("Kickoff route requires a receiving team")
            receiving_state = _orient_to_team(node.state, receiver)
            allow_td = not node.previous_kickoff_was_touchdown
            for outcome in kickoff_outcomes(allow_return_touchdown=allow_td):
                applied = apply_physical_outcome(receiving_state, outcome)
                was_td = outcome.name == "return_touchdown"
                queue.append(_node_from_applied(
                    applied, node,
                    probability=node.probability*outcome.probability,
                    previous_kickoff_was_touchdown=was_td,
                ))
            continue

        node = _apply_long_runoff(node)
        if node.period_ended:
            queue.append(replace(node, depth=node.depth+1))
            continue
        leaves.append(ResolvedLeaf(
            kind="scrimmage", probability=node.probability, state=node.state,
        ))

    # Merge identical WP-ready states and identical terminal values.
    scrimmage_mass = defaultdict(float)
    terminal_mass = defaultdict(float)
    for leaf in leaves:
        if leaf.kind == "scrimmage":
            scrimmage_mass[leaf.state] += leaf.probability
        else:
            terminal_mass[leaf.terminal_wp] += leaf.probability
    merged = [
        ResolvedLeaf("scrimmage", probability, state=leaf_state)
        for leaf_state, probability in scrimmage_mass.items()
    ] + [
        ResolvedLeaf("terminal", probability, terminal_wp=value)
        for value, probability in terminal_mass.items()
    ]
    if abs(sum(item.probability for item in merged)-1) > 1e-8:
        raise RuntimeError("Resolved leaf probability mass does not sum to one")
    return merged


def expected_win_probability(
    leaves: list[ResolvedLeaf], *, original_team: str,
    wp_predictor: Callable[[ScrimmageState], float],
) -> float:
    total = 0.0
    for leaf in leaves:
        if leaf.kind == "terminal":
            wp = leaf.terminal_wp
        else:
            wp = float(wp_predictor(leaf.state))
            if leaf.state.possession_team != original_team:
                wp = 1-wp
        total += leaf.probability*wp
    return total


def expected_halftime_margin(
    leaves: list[ResolvedLeaf], *, original_team: str,
    margin_predictor: Callable[[ScrimmageState], float],
) -> float:
    """Return expected halftime margin from the original offense's perspective."""
    total = 0.0
    for leaf in leaves:
        if leaf.kind == "terminal" or leaf.state is None:
            raise ValueError("Halftime-margin evaluation requires first-half states")
        state = leaf.state
        if state.qtr == 2 and state.half_seconds_remaining == 0:
            margin = float(state.score_differential)
        else:
            margin = float(margin_predictor(state))
        if state.possession_team != original_team:
            margin = -margin
        total += leaf.probability * margin
    return total
