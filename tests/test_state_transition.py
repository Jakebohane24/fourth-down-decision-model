import pytest

from src.go_model.post_whistle import ScrimmageState
from src.state_transition import (
    PhysicalOutcome, apply_outcome_distribution, apply_physical_outcome,
    field_goal_prediction_to_physical_outcomes,
    missed_field_goal_resulting_own_yard,
)


def state(**changes):
    values = dict(
        possession_team="BUF", defensive_team="KC", home_team="BUF",
        yardline_100=32, down=4, ydstogo=4, score_differential=-2,
        qtr=4, game_seconds_remaining=300, half_seconds_remaining=300,
        possession_timeouts=2, defense_timeouts=3,
    )
    values.update(changes)
    return ScrimmageState(**values)


def test_made_field_goal_adds_points_and_routes_to_kickoff():
    result = apply_physical_outcome(state(), PhysicalOutcome(
        name="made", probability=.8, elapsed_seconds=5,
        possession_result="same", next_transition="kickoff",
        points_for_possession_team=3,
    ))
    assert result.state.score_differential == 1
    assert result.state.game_seconds_remaining == 295
    assert result.next_transition == "kickoff"
    assert result.scoring_team == "BUF"
    assert result.kickoff_receiving_team == "KC"


def test_possession_change_reorients_state_and_creates_first_down():
    result = apply_physical_outcome(state(), PhysicalOutcome(
        name="blocked", probability=1, elapsed_seconds=7,
        possession_result="opponent", next_transition="scrimmage",
        resulting_own_yard=40,
    ))
    assert result.state.possession_team == "KC"
    assert result.state.defensive_team == "BUF"
    assert result.state.score_differential == 2
    assert result.state.possession_timeouts == 3
    assert result.state.defense_timeouts == 2
    assert result.state.yardline_100 == 60
    assert result.state.down == 1
    assert result.state.ydstogo == 10


def test_post_play_timeout_is_consumed_when_clock_remains_live():
    result = apply_physical_outcome(state(), PhysicalOutcome(
        name="converted", probability=1, elapsed_seconds=6,
        possession_result="same", next_transition="scrimmage",
        resulting_own_yard=72, post_play_runoff_seconds=1,
        consume_possession_timeout_after_play=True,
    ))
    assert result.state.possession_timeouts == 1


def test_post_play_timeout_is_preserved_when_play_reaches_warning():
    result = apply_physical_outcome(
        state(game_seconds_remaining=126, half_seconds_remaining=126),
        PhysicalOutcome(
            name="converted", probability=1, elapsed_seconds=6,
            possession_result="same", next_transition="scrimmage",
            resulting_own_yard=72, post_play_runoff_seconds=1,
            consume_possession_timeout_after_play=True,
        ),
    )
    assert result.play_crossed_two_minute_warning
    assert result.state.possession_timeouts == 2


def test_scrimmage_inside_ten_becomes_first_and_goal():
    result = apply_physical_outcome(state(), PhysicalOutcome(
        name="return", probability=1, elapsed_seconds=9,
        possession_result="opponent", next_transition="scrimmage",
        resulting_own_yard=94,
    ))
    assert result.state.yardline_100 == 6
    assert result.state.ydstogo == 6


def test_touchdown_routes_to_extra_point_without_assuming_kickoff():
    result = apply_physical_outcome(state(), PhysicalOutcome(
        name="touchdown", probability=1, elapsed_seconds=6,
        possession_result="same", next_transition="extra_point",
        points_for_possession_team=6,
    ))
    assert result.state.score_differential == 4
    assert result.next_transition == "extra_point"
    assert result.scoring_team == "BUF"
    assert result.kickoff_receiving_team is None


def test_duration_is_capped_and_period_end_is_marked():
    result = apply_physical_outcome(
        state(game_seconds_remaining=3, half_seconds_remaining=3),
        PhysicalOutcome(
            name="made", probability=1, elapsed_seconds=5,
            possession_result="same", next_transition="kickoff",
            points_for_possession_team=3,
        ),
    )
    assert result.elapsed_seconds == 3
    assert result.state.game_seconds_remaining == 0
    assert result.period_ended is True


def test_distribution_requires_probabilities_to_sum_to_one():
    with pytest.raises(ValueError, match="sum to one"):
        apply_outcome_distribution(state(), [PhysicalOutcome(
            name="x", probability=.5, elapsed_seconds=1,
            possession_result="same", next_transition="kickoff",
            points_for_possession_team=3,
        )])


def test_field_goal_adapter_builds_all_generic_outcomes():
    prediction = {
        "kick_distance": 50,
        "outcomes": [
            {"name": "made", "probability": .7, "duration_seconds": 4},
            {"name": "missed", "probability": .28, "duration_seconds": 5},
            {
                "name": "blocked_defense_gain_1_10", "probability": .02,
                "duration_seconds": 6, "next_own_yard": 35,
            },
        ]
    }
    outcomes = field_goal_prediction_to_physical_outcomes(
        prediction, missed_resulting_own_yard=40,
    )
    applied = apply_outcome_distribution(state(), outcomes)
    assert [item.next_transition for item in applied] == [
        "kickoff", "scrimmage", "scrimmage",
    ]
    assert applied[1].state.yardline_100 == 60
    assert applied[2].state.yardline_100 == 65


def test_standard_missed_field_goal_placement():
    assert missed_field_goal_resulting_own_yard(25) == 20
    assert missed_field_goal_resulting_own_yard(30) == 20
    assert missed_field_goal_resulting_own_yard(50) == 40
    assert missed_field_goal_resulting_own_yard(65) == 55


def test_field_goal_adapter_derives_standard_missed_placement():
    prediction = {
        "kick_distance": 50,
        "outcomes": [
            {"name": "made", "probability": .8, "duration_seconds": 5},
            {"name": "missed", "probability": .2, "duration_seconds": 5},
        ],
    }
    outcomes = field_goal_prediction_to_physical_outcomes(prediction)
    missed = next(item for item in outcomes if item.name == "missed")
    assert missed.resulting_own_yard == 40
