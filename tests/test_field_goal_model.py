import numpy as np
import pandas as pd
import pytest

from scripts.train_fg_league_curve import (
    apply_logit_offset, era_alpha_weight, fit_logit_offset,
    fit_weighted_logit_offset,
)
from src.field_goal_model.data import RAW_COLUMNS, apply_block_overlay, build_field_goal_frame
from src.field_goal_model.blocked import (
    apply_detailed_block_overlay, blocked_field_goal_scenarios,
)
from src.field_goal_model.duration import (
    capped_field_goal_duration_seconds, field_goal_duration_seconds,
)
from src.field_goal_model.model import era_alpha_weight, long_alpha_weight


def fg_row(**updates):
    row = {column: 0 for column in RAW_COLUMNS}
    row.update({
        "game_id": "g", "play_id": 1, "season": 2022, "week": 1,
        "season_type": "REG", "kick_distance": 45, "field_goal_attempt": 1,
        "field_goal_result": "made", "kicker_player_id": "k",
        "kicker_player_name": "K", "play_deleted": 0, "aborted_play": 0,
    })
    row.update(updates)
    return row


def test_fg_frame_excludes_blocks_and_invalid_plays():
    raw = pd.DataFrame([
        fg_row(play_id=1), fg_row(play_id=2, field_goal_result="missed"),
        fg_row(play_id=3, field_goal_result="blocked"),
        fg_row(play_id=4, play_deleted=1),
    ])
    frame = build_field_goal_frame(raw)
    assert frame["made"].tolist() == [1, 0]


def test_fg_block_overlay_sums_to_one():
    result = apply_block_overlay(.75)
    assert result == pytest.approx({"made": .7365, "missed": .2455, "blocked": .018})
    assert sum(result.values()) == pytest.approx(1)


def test_logit_offset_matches_observed_mean():
    baseline = np.array([0.70, 0.80, 0.90, 0.95])
    target = np.array([1, 0, 1, 1])
    alpha = fit_logit_offset(target, baseline)
    shifted = apply_logit_offset(baseline, alpha)
    assert shifted.mean() == pytest.approx(target.mean())


def test_era_alpha_weight_tapers_after_50_yards():
    distances = np.array([49, 50, 51, 55, 57, 60])
    assert era_alpha_weight(distances) == pytest.approx([1, 1, .9, .5, .3, 0])


def test_weighted_logit_offset_has_zero_weighted_score():
    baseline = np.array([0.70, 0.80, 0.90, 0.95])
    target = np.array([1, 0, 1, 1])
    weight = np.array([1, 1, .5, .3])
    alpha = fit_weighted_logit_offset(target, baseline, weight)
    shifted = apply_logit_offset(baseline, alpha * weight)
    assert np.sum(weight * (shifted - target)) == pytest.approx(0, abs=1e-10)


def test_detailed_block_scenarios_sum_to_one_and_move_from_scrimmage():
    scenarios = blocked_field_goal_scenarios(25)
    assert len(scenarios) == 5
    assert all(item.possession == "defense" for item in scenarios)
    assert sum(item.probability_given_block for item in scenarios) == pytest.approx(1)
    ordinary = {item.name: item for item in scenarios}
    assert ordinary["blocked_defense_nonpositive"].next_own_yard == 22
    assert ordinary["blocked_defense_gain_1_10"].next_own_yard == 33
    assert ordinary["blocked_defense_gain_41_plus"].next_own_yard == 83


def test_detailed_block_overlay_preserves_fixed_block_probability():
    result = apply_detailed_block_overlay(.75, 25)
    blocked = sum(value for name, value in result.items() if name.startswith("blocked_"))
    assert blocked == pytest.approx(.018)
    assert sum(result.values()) == pytest.approx(1)


def test_field_goal_representative_durations():
    assert field_goal_duration_seconds("made", kick_distance=49) == 4
    assert field_goal_duration_seconds("made", kick_distance=50) == 5
    assert field_goal_duration_seconds("missed") == 5
    assert field_goal_duration_seconds("blocked_defense_nonpositive") == 5
    assert field_goal_duration_seconds("blocked_defense_gain_1_10") == 6
    assert field_goal_duration_seconds("blocked_defense_gain_11_20") == 7
    assert field_goal_duration_seconds("blocked_defense_gain_21_40") == 10
    assert field_goal_duration_seconds("blocked_defense_gain_41_plus") == 11


def test_field_goal_duration_is_capped_at_period_end():
    assert capped_field_goal_duration_seconds(
        "made", kick_distance=55, quarter_seconds_remaining=3,
    ) == 3


def test_production_alpha_weights_follow_agreed_tapers():
    assert era_alpha_weight(np.array([50, 55, 57])) == pytest.approx([1, .5, .3])
    assert long_alpha_weight(np.array([44, 45, 47.5, 50, 60])) == pytest.approx(
        [0, 0, .5, 1, 1]
    )
