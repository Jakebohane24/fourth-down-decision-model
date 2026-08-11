import math

import pytest

from src.go_model.post_whistle import ScrimmageState
from src.recursive_resolver import (
    XP_MADE_PROBABILITY,
    expected_halftime_margin,
    expected_win_probability,
    kickoff_outcomes,
    resolve_outcomes,
)
from src.state_transition import PhysicalOutcome


def state(
    *,
    possession="A",
    defense="B",
    qtr=4,
    game_seconds=3,
    half_seconds=3,
    score_diff=0,
    yardline=50,
):
    return ScrimmageState(
        possession_team=possession,
        defensive_team=defense,
        home_team="A",
        yardline_100=yardline,
        down=4,
        ydstogo=2,
        score_differential=score_diff,
        qtr=qtr,
        game_seconds_remaining=game_seconds,
        half_seconds_remaining=half_seconds,
        possession_timeouts=3,
        defense_timeouts=3,
    )


def test_guaranteed_extra_point_is_resolved_before_game_end():
    touchdown = PhysicalOutcome(
        name="go_touchdown",
        probability=1.0,
        possession_result="same",
        points_for_possession_team=6,
        next_transition="extra_point",
        elapsed_seconds=3,
    )

    leaves = resolve_outcomes(
        state(score_diff=-7),
        [touchdown],
        opening_kicking_team="A",
    )

    tied = sum(x.probability for x in leaves if x.terminal_wp == 0.5)
    lost = sum(x.probability for x in leaves if x.terminal_wp == 0.0)
    assert tied == pytest.approx(XP_MADE_PROBABILITY)
    assert lost == pytest.approx(1.0 - XP_MADE_PROBABILITY)


def test_fourth_quarter_terminal_scoring_is_exact():
    made_fg = PhysicalOutcome(
        name="made_fg",
        probability=1.0,
        possession_result="same",
        points_for_possession_team=3,
        next_transition="kickoff",
        elapsed_seconds=3,
    )
    leaves = resolve_outcomes(
        state(score_diff=-2),
        [made_fg],
        opening_kicking_team="A",
    )
    assert len(leaves) == 1
    assert leaves[0].terminal_wp == 1.0


def test_long_runoff_stops_at_two_minute_warning():
    converted = PhysicalOutcome(
        name="converted",
        probability=1.0,
        possession_result="same",
        resulting_own_yard=55,
        next_transition="scrimmage",
        elapsed_seconds=3,
        post_play_runoff_seconds=35,
    )
    leaves = resolve_outcomes(
        state(game_seconds=150, half_seconds=150),
        [converted],
        opening_kicking_team="A",
    )
    assert len(leaves) == 1
    assert leaves[0].state.game_seconds_remaining == 120
    assert leaves[0].state.half_seconds_remaining == 120


def test_play_that_crosses_warning_gets_no_additional_runoff():
    converted = PhysicalOutcome(
        name="converted",
        probability=1.0,
        possession_result="same",
        resulting_own_yard=55,
        next_transition="scrimmage",
        elapsed_seconds=10,
        post_play_runoff_seconds=35,
    )
    leaves = resolve_outcomes(
        state(game_seconds=125, half_seconds=125),
        [converted],
        opening_kicking_team="A",
    )
    assert leaves[0].state.game_seconds_remaining == 115


def test_halftime_kickoff_goes_to_opening_kicking_team():
    failed = PhysicalOutcome(
        name="failed_go",
        probability=1.0,
        possession_result="opponent",
        resulting_own_yard=50,
        next_transition="scrimmage",
        elapsed_seconds=5,
    )
    leaves = resolve_outcomes(
        state(qtr=2, game_seconds=1805, half_seconds=5),
        [failed],
        opening_kicking_team="A",
    )
    assert sum(x.probability for x in leaves) == pytest.approx(1.0)
    assert all(x.state.qtr == 3 for x in leaves)
    # Most branches remain with the scheduled receiver; turnover and the
    # recursively resolved return-TD branch can put B in possession.
    receiving_team_mass = sum(
        x.probability for x in leaves if x.state.possession_team == "A"
    )
    assert receiving_team_mass > 0.99
    assert any(
        x.state.possession_team == "A" and x.state.yardline_100 == 65
        for x in leaves
    )


def test_halftime_margin_stops_before_second_half_kickoff():
    made_fg = PhysicalOutcome(
        name="made_fg", probability=1.0, possession_result="same",
        points_for_possession_team=3, next_transition="kickoff",
        elapsed_seconds=5,
    )
    leaves = resolve_outcomes(
        state(qtr=2, game_seconds=1805, half_seconds=5, score_diff=-2),
        [made_fg], opening_kicking_team="A", stop_at_halftime=True,
    )
    assert len(leaves) == 1
    assert leaves[0].state.qtr == 2
    assert leaves[0].state.half_seconds_remaining == 0
    assert expected_halftime_margin(
        leaves, original_team="A", margin_predictor=lambda _: 999,
    ) == pytest.approx(1.0)


def test_kickoff_return_touchdown_can_be_removed_and_renormalized():
    outcomes = kickoff_outcomes(allow_return_touchdown=False)
    assert sum(x.probability for x in outcomes) == pytest.approx(1.0)
    assert not any(x.name == "kickoff_return_touchdown" for x in outcomes)


def test_expected_wp_complements_model_for_opponent_possession():
    leaf = resolve_outcomes(
        state(),
        [
            PhysicalOutcome(
                name="change_possession",
                probability=1.0,
                possession_result="opponent",
                resulting_own_yard=50,
                next_transition="scrimmage",
                elapsed_seconds=0,
            )
        ],
        opening_kicking_team="A",
    )[0]
    value = expected_win_probability(
        [leaf], wp_predictor=lambda _: 0.7, original_team="A"
    )
    assert value == pytest.approx(0.3)
