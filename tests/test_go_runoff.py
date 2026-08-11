import pandas as pd

from scripts.train_go_conversion_runoff import next_scrimmage_states


def test_next_scrimmage_skips_non_snap_rows():
    raw = pd.DataFrame([
        {"game_id": "g", "play_id": 1, "play": 1, "down": 4,
         "play_deleted": 0, "aborted_play": 0, "game_seconds_remaining": 500,
         "qtr": 4, "timeout": 0},
        {"game_id": "g", "play_id": 2, "play": 0, "down": None,
         "play_deleted": 0, "aborted_play": 0, "game_seconds_remaining": 495,
         "qtr": 4, "timeout": 1},
        {"game_id": "g", "play_id": 3, "play": 1, "down": 1,
         "play_deleted": 0, "aborted_play": 0, "game_seconds_remaining": 470,
         "qtr": 4, "timeout": 0},
    ])
    result = next_scrimmage_states(raw)
    assert result.loc[0, "next_snap_game_seconds"] == 470
    assert result.loc[0, "next_snap_qtr"] == 4
    assert bool(result.loc[0, "timeout_before_next_snap"])
