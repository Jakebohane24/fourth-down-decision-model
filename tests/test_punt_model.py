import pandas as pd
import pytest

from src.punt_model.data import (
    RAW_COLUMNS,
    PUNT_OUTCOME_CLASSES,
    apply_block_overlay,
    blocked_outcome_probabilities,
    build_punt_frame,
)


def punt_row(**updates):
    row = {column: 0 for column in RAW_COLUMNS}
    row.update({
        "game_id": "2022_01_A_B", "play_id": 1, "season": 2022, "week": 1,
        "season_type": "REG", "posteam_type": "home", "posteam": "A",
        "defteam": "B", "qtr": 2, "down": 4, "yardline_100": 74,
        "game_seconds_remaining": 2000, "half_seconds_remaining": 200,
        "posteam_timeouts_remaining": 3, "defteam_timeouts_remaining": 3,
        "punt_attempt": 1, "play": 0, "play_deleted": 0, "aborted_play": 0,
        "next_posteam": "B", "next_yardline_100": 69, "next_qtr": 2,
    })
    row.update(updates)
    return row


def test_punt_destination_and_special_outcomes():
    raw = pd.DataFrame([
        punt_row(play_id=1, next_yardline_100=97),
        punt_row(play_id=2, next_yardline_100=92),
        punt_row(play_id=3, next_yardline_100=87),
        punt_row(play_id=4, next_yardline_100=82),
        punt_row(play_id=5, touchback=1, next_yardline_100=80),
        punt_row(play_id=6, next_yardline_100=75),
        punt_row(play_id=7, next_yardline_100=65),
        punt_row(play_id=8, next_yardline_100=55),
        punt_row(play_id=9, next_yardline_100=40),
        punt_row(play_id=10, return_touchdown=1, next_posteam="A"),
        punt_row(play_id=11, next_posteam="A", next_yardline_100=45),
        punt_row(play_id=12, punt_blocked=1),
    ])
    assert build_punt_frame(raw)["outcome_class"].tolist() == [
        "receiving_1_5", "receiving_6_10", "receiving_11_15",
        "receiving_16_20", "touchback", "receiving_21_30",
        "receiving_31_40", "receiving_41_50", "receiving_opponent_half",
        "return_touchdown", "kicking_team_recovery",
    ]


def test_block_overlay_probabilities_follow_user_curves():
    own_20 = blocked_outcome_probabilities(20)
    assert own_20 == pytest.approx({
        "blocked_touchdown": 0.40,
        "blocked_safety": 0.15,
        "blocked_normal": 0.45,
    })
    midfield = blocked_outcome_probabilities(50)
    assert midfield == pytest.approx({
        "blocked_touchdown": 0.25,
        "blocked_safety": 0.0,
        "blocked_normal": 0.75,
    })
    opponent_20 = blocked_outcome_probabilities(80)
    assert opponent_20 == pytest.approx({
        "blocked_touchdown": 0.0,
        "blocked_safety": 0.0,
        "blocked_normal": 1.0,
    })


def test_block_overlay_scales_main_model_and_sums_to_one():
    base = {name: 1 / len(PUNT_OUTCOME_CLASSES) for name in PUNT_OUTCOME_CLASSES}
    combined = apply_block_overlay(base, kicking_own_yard=20)
    assert sum(combined.values()) == pytest.approx(1)
    assert sum(combined[name] for name in PUNT_OUTCOME_CLASSES) == pytest.approx(.995)
    assert combined["blocked_touchdown"] == pytest.approx(.002)
