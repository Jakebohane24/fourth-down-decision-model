import pandas as pd

from src.go_model.data import RAW_COLUMNS, build_go_frame
from src.go_model.training import TwoStageLogistic


def go_row(**updates):
    row = {column: 0 for column in RAW_COLUMNS}
    row.update(
        {
            "game_id": "2022_01_A_B",
            "play_id": 1,
            "season": 2022,
            "week": 1,
            "season_type": "REG",
            "posteam_type": "home",
            "qtr": 2,
            "down": 4,
            "ydstogo": 2,
            "yardline_100": 50,
            "goal_to_go": 0,
            "game_seconds_remaining": 2000,
            "half_seconds_remaining": 200,
            "posteam_timeouts_remaining": 3,
            "defteam_timeouts_remaining": 3,
            "score_differential": 0,
            "yards_gained": 0,
            "fourth_down_failed": 1,
            "play": 1,
            "play_deleted": 0,
            "aborted_play": 0,
            "time_of_day": None,
            "end_clock_time": None,
        }
    )
    row.update(updates)
    return row


def test_go_outcome_taxonomy():
    raw = pd.DataFrame(
        [
            go_row(play_id=1, yards_gained=-1),
            go_row(play_id=2, yards_gained=1),
            go_row(play_id=3, interception=1),
            go_row(play_id=4, fourth_down_failed=0, fourth_down_converted=1, yards_gained=3),
            go_row(play_id=5, fourth_down_failed=0, fourth_down_converted=1, yards_gained=8),
            go_row(play_id=6, fourth_down_failed=0, fourth_down_converted=1, yards_gained=20),
            go_row(play_id=7, fourth_down_failed=0, fourth_down_converted=1, yards_gained=2, touchdown=1),
        ]
    )
    assert build_go_frame(raw)["outcome_class"].tolist() == [
        "failed_nonpositive",
        "failed_positive",
        "failed_turnover",
        "converted_short",
        "converted_medium",
        "converted_long",
        "touchdown",
    ]


def test_go_duration_is_snap_to_whistle_and_rejects_outliers():
    raw = pd.DataFrame([
        go_row(
            play_id=10,
            time_of_day="2024-09-08T19:00:32.253Z",
            end_clock_time="2024-09-08T19:00:36.753Z",
        ),
        go_row(
            play_id=11,
            time_of_day="2024-09-08T19:00:32.253Z",
            end_clock_time="2024-09-08T19:01:32.253Z",
        ),
    ])
    durations = build_go_frame(raw)["play_duration_seconds"]
    assert durations.iloc[0] == 4.5
    assert pd.isna(durations.iloc[1])
