import pandas as pd
import pytest

from src.wp.data import (
    RAW_COLUMNS,
    TEAM_EPA_FEATURES,
    TEAM_SPREAD_FORM_FEATURES,
    TEAM_THIRD_DOWN_FEATURES,
    add_team_epa_features,
    add_team_spread_features,
    add_team_third_down_features,
    build_team_epa_ratings,
    build_team_spread_ratings,
    build_team_third_down_ratings,
    build_wp_frame,
)
from src.wp.training import SeasonSplit, split_frame


def raw_row(**updates):
    row = {column: 0 for column in RAW_COLUMNS}
    row.update(
        {
            "game_id": "2019_01_A_B",
            "play_id": 1,
            "season": 2019,
            "week": 1,
            "season_type": "REG",
            "posteam": "A",
            "posteam_type": "away",
            "qtr": 1,
            "down": 1,
            "ydstogo": 10,
            "yardline_100": 75,
            "goal_to_go": 0,
            "game_seconds_remaining": 3600,
            "half_seconds_remaining": 1800,
            "posteam_timeouts_remaining": 3,
            "defteam_timeouts_remaining": 3,
            "score_differential": 0,
            "spread_line": 4,
            "total_line": 45,
            "result": 7,
            "play": 1,
            "play_deleted": 0,
            "aborted_play": 0,
        }
    )
    row.update(updates)
    return row


def test_build_wp_frame_uses_possession_perspective_and_equal_game_weight() -> None:
    raw = pd.DataFrame(
        [
            raw_row(play_id=1, posteam_type="home", result=7),
            raw_row(play_id=2, posteam_type="away", result=7),
        ]
    )
    frame = build_wp_frame(raw)

    assert frame["possession_team_won"].tolist() == [1, 0]
    assert frame["possession_spread"].tolist() == [4, -4]
    assert frame["game_weight"].tolist() == pytest.approx([0.5, 0.5])


def test_build_wp_frame_excludes_ties_and_invalid_plays() -> None:
    raw = pd.DataFrame(
        [
            raw_row(game_id="tie", result=0),
            raw_row(game_id="deleted", play_deleted=1),
            raw_row(game_id="valid"),
        ]
    )
    frame = build_wp_frame(raw)
    assert frame["game_id"].tolist() == ["valid"]


def test_chronological_split_keeps_games_disjoint() -> None:
    raw = pd.DataFrame(
        [
            raw_row(game_id="train", season=2022),
            raw_row(game_id="validation", season=2023),
            raw_row(game_id="test", season=2024),
        ]
    )
    frame = build_wp_frame(raw)
    partitions = split_frame(
        frame,
        SeasonSplit(train_through=2022, validation_season=2023, test_seasons=(2024,)),
    )
    assert set(partitions["train"]["game_id"]) == {"train"}
    assert set(partitions["validation"]["game_id"]) == {"validation"}
    assert set(partitions["test"]["game_id"]) == {"test"}


def team_game_rows(week: int, a_epa: float, b_epa: float) -> list[dict]:
    game_id = f"2019_{week:02d}_A_B"
    return [
        raw_row(
            game_id=game_id,
            play_id=1,
            week=week,
            posteam="A",
            defteam="B",
            home_team="B",
            away_team="A",
            posteam_type="away",
            play_type="run",
            epa=a_epa,
        ),
        raw_row(
            game_id=game_id,
            play_id=2,
            week=week,
            posteam="B",
            defteam="A",
            home_team="B",
            away_team="A",
            posteam_type="home",
            play_type="run",
            epa=b_epa,
        ),
    ]


def test_team_epa_ratings_use_only_five_prior_games() -> None:
    raw = pd.DataFrame(
        [
            row
            for week in range(1, 7)
            for row in team_game_rows(week, a_epa=float(week), b_epa=-float(week))
        ]
    )
    ratings = build_team_epa_ratings(raw)
    week_six_a = ratings.loc[
        ratings["game_id"].eq("2019_06_A_B") & ratings["team"].eq("A")
    ].iloc[0]

    assert week_six_a["prior_games"] == 5
    assert week_six_a["offense_epa"] == pytest.approx(3.0)
    assert week_six_a["defense_epa_allowed"] == pytest.approx(-3.0)


def test_team_epa_join_requires_five_prior_games_for_both_teams() -> None:
    raw = pd.DataFrame(
        [
            row
            for week in range(1, 7)
            for row in team_game_rows(week, a_epa=float(week), b_epa=-float(week))
        ]
    )
    frame = add_team_epa_features(build_wp_frame(raw), raw)

    assert set(frame["week"]) == {6}
    assert frame[TEAM_EPA_FEATURES].notna().all().all()
    assert frame.groupby("game_id")["game_weight"].sum().iloc[0] == pytest.approx(1)


def test_spread_form_uses_only_five_prior_team_results() -> None:
    rows = []
    for week in range(1, 7):
        week_rows = team_game_rows(week, a_epa=0, b_epa=0)
        for row in week_rows:
            row["result"] = -float(week)
            row["spread_line"] = 0.0
        rows.extend(week_rows)
    raw = pd.DataFrame(rows)

    ratings = build_team_spread_ratings(raw)
    week_six_a = ratings.loc[
        ratings["game_id"].eq("2019_06_A_B") & ratings["team"].eq("A")
    ].iloc[0]
    assert week_six_a["spread_form"] == pytest.approx(3.0)

    frame = add_team_spread_features(build_wp_frame(raw), raw)
    a_state = frame.loc[
        frame["game_id"].eq("2019_06_A_B") & frame["posteam"].eq("A")
    ].iloc[0]
    assert set(frame["week"]) == {6}
    assert a_state[TEAM_SPREAD_FORM_FEATURES[0]] == pytest.approx(6.0)


def test_third_down_rating_uses_attempt_weighted_five_prior_games() -> None:
    rows = []
    for week in range(1, 7):
        week_rows = team_game_rows(week, a_epa=0, b_epa=0)
        week_rows[0]["third_down_converted"] = int(week <= 3)
        week_rows[0]["third_down_failed"] = int(week > 3)
        week_rows[1]["third_down_converted"] = int(week == 1)
        week_rows[1]["third_down_failed"] = int(week != 1)
        rows.extend(week_rows)
    raw = pd.DataFrame(rows)

    ratings = build_team_third_down_ratings(raw)
    week_six_a = ratings.loc[
        ratings["game_id"].eq("2019_06_A_B") & ratings["team"].eq("A")
    ].iloc[0]
    assert week_six_a["offense_third_down_rate"] == pytest.approx(0.6)
    assert week_six_a["defense_third_down_rate_allowed"] == pytest.approx(0.2)

    frame = add_team_third_down_features(build_wp_frame(raw), raw)
    assert set(frame["week"]) == {6}
    assert frame[TEAM_THIRD_DOWN_FEATURES].notna().all().all()
