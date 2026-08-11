"""Point-in-time construction of possession-perspective WP training rows."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


RAW_COLUMNS = [
    "game_id",
    "play_id",
    "home_team",
    "away_team",
    "season",
    "week",
    "season_type",
    "posteam",
    "defteam",
    "posteam_type",
    "qtr",
    "down",
    "ydstogo",
    "yardline_100",
    "goal_to_go",
    "game_seconds_remaining",
    "half_seconds_remaining",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "score_differential",
    "spread_line",
    "total_line",
    "result",
    "play_type",
    "epa",
    "play",
    "play_deleted",
    "aborted_play",
    "third_down_converted",
    "third_down_failed",
]

WP_FEATURES = [
    "score_differential",
    "game_seconds_remaining",
    "half_seconds_remaining",
    "qtr",
    "yardline_100",
    "down",
    "ydstogo",
    "goal_to_go",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "home_possession",
    "possession_spread",
    "pregame_total",
]

TEAM_EPA_FEATURES = [
    "posteam_epa_matchup_edge",
    "opponent_epa_matchup_edge",
]

TEAM_EPA_COMPONENTS = [
    "posteam_offense_epa",
    "posteam_defense_epa_allowed",
    "opponent_offense_epa",
    "opponent_defense_epa_allowed",
]

TEAM_SPREAD_FORM_FEATURES = ["relative_spread_form"]

TEAM_THIRD_DOWN_FEATURES = ["third_down_conversion_rate_diff"]


def build_team_third_down_ratings(raw: pd.DataFrame) -> pd.DataFrame:
    """Build attempt-weighted third-down ratings from five completed games."""

    required = {
        "game_id",
        "season",
        "week",
        "home_team",
        "away_team",
        "posteam",
        "defteam",
        "play_deleted",
        "aborted_play",
        "third_down_converted",
        "third_down_failed",
    }
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"Missing third-down source columns: {missing}")

    games = raw.loc[
        :, ["game_id", "season", "week", "home_team", "away_team"]
    ].drop_duplicates("game_id")
    home = games.rename(columns={"home_team": "team"}).loc[
        :, ["game_id", "season", "week", "team"]
    ]
    away = games.rename(columns={"away_team": "team"}).loc[
        :, ["game_id", "season", "week", "team"]
    ]
    team_games = pd.concat([home, away], ignore_index=True)

    attempts = raw.loc[
        raw["posteam"].notna()
        & raw["defteam"].notna()
        & raw["play_deleted"].fillna(0).eq(0)
        & raw["aborted_play"].fillna(0).eq(0)
        & (
            raw["third_down_converted"].fillna(0).eq(1)
            | raw["third_down_failed"].fillna(0).eq(1)
        )
    ].copy()
    attempts["converted"] = attempts["third_down_converted"].fillna(0)
    offense = (
        attempts.groupby(["game_id", "season", "week", "posteam"], as_index=False)
        .agg(offense_conversions=("converted", "sum"), offense_attempts=("converted", "size"))
        .rename(columns={"posteam": "team"})
    )
    defense = (
        attempts.groupby(["game_id", "season", "week", "defteam"], as_index=False)
        .agg(defense_conversions_allowed=("converted", "sum"), defense_attempts=("converted", "size"))
        .rename(columns={"defteam": "team"})
    )
    keys = ["game_id", "season", "week", "team"]
    team_games = team_games.merge(offense, on=keys, how="left").merge(
        defense, on=keys, how="left"
    )
    count_columns = [
        "offense_conversions",
        "offense_attempts",
        "defense_conversions_allowed",
        "defense_attempts",
    ]
    team_games[count_columns] = team_games[count_columns].fillna(0)
    team_games = team_games.sort_values(["team", "season", "week", "game_id"])
    grouping = team_games.groupby(["team", "season"], sort=False)
    for column in count_columns:
        team_games[f"prior5_{column}"] = grouping[column].transform(
            lambda values: values.shift(1).rolling(5, min_periods=5).sum()
        )
    team_games["offense_third_down_rate"] = (
        team_games["prior5_offense_conversions"]
        / team_games["prior5_offense_attempts"]
    )
    team_games["defense_third_down_rate_allowed"] = (
        team_games["prior5_defense_conversions_allowed"]
        / team_games["prior5_defense_attempts"]
    )
    team_games["third_down_prior_games"] = grouping.cumcount().clip(upper=5)
    return team_games.loc[
        :,
        [
            *keys,
            "third_down_prior_games",
            "offense_third_down_rate",
            "defense_third_down_rate_allowed",
        ],
    ]


def add_team_third_down_features(
    wp_frame: pd.DataFrame, raw: pd.DataFrame
) -> pd.DataFrame:
    """Attach the offense-versus-opponent-defense prior-five 3D rate edge."""

    ratings = build_team_third_down_ratings(raw)
    possession = ratings.rename(
        columns={
            "team": "posteam",
            "third_down_prior_games": "posteam_third_down_prior_games",
            "offense_third_down_rate": "posteam_third_down_rate",
            "defense_third_down_rate_allowed": "posteam_third_down_rate_allowed",
        }
    )
    opponent = ratings.rename(
        columns={
            "team": "defteam",
            "third_down_prior_games": "opponent_third_down_prior_games",
            "offense_third_down_rate": "opponent_third_down_rate",
            "defense_third_down_rate_allowed": "opponent_third_down_rate_allowed",
        }
    )
    keys = ["game_id", "season", "week"]
    frame = wp_frame.merge(
        possession, on=[*keys, "posteam"], how="left", validate="many_to_one"
    ).merge(opponent, on=[*keys, "defteam"], how="left", validate="many_to_one")
    frame[TEAM_THIRD_DOWN_FEATURES[0]] = (
        frame["posteam_third_down_rate"]
        - frame["opponent_third_down_rate_allowed"]
    )
    frame = frame.loc[
        frame["posteam_third_down_prior_games"].eq(5)
        & frame["opponent_third_down_prior_games"].eq(5)
    ].dropna(subset=TEAM_THIRD_DOWN_FEATURES)
    game_rows = frame.groupby("game_id")["play_id"].transform("count")
    frame["game_weight"] = 1.0 / game_rows
    return frame.reset_index(drop=True)


def build_team_spread_ratings(raw: pd.DataFrame) -> pd.DataFrame:
    """Calculate each team's prior-five average margin above expectation."""

    required = {
        "game_id",
        "season",
        "week",
        "home_team",
        "away_team",
        "result",
        "spread_line",
    }
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"Missing spread-form source columns: {missing}")

    games = (
        raw.loc[:, list(required)]
        .dropna(subset=list(required))
        .drop_duplicates("game_id")
        .copy()
    )
    home = games.loc[:, ["game_id", "season", "week", "home_team"]].rename(
        columns={"home_team": "team"}
    )
    home["points_above_spread"] = games["result"] - games["spread_line"]
    away = games.loc[:, ["game_id", "season", "week", "away_team"]].rename(
        columns={"away_team": "team"}
    )
    away["points_above_spread"] = -games["result"] + games["spread_line"]
    team_games = pd.concat([home, away], ignore_index=True).sort_values(
        ["team", "season", "week", "game_id"]
    )
    grouping = team_games.groupby(["team", "season"], sort=False)
    team_games["spread_form"] = grouping["points_above_spread"].transform(
        lambda values: values.shift(1).rolling(5, min_periods=5).mean()
    )
    team_games["prior_games"] = grouping.cumcount().clip(upper=5)
    return team_games.loc[
        :, ["game_id", "season", "week", "team", "prior_games", "spread_form"]
    ]


def add_team_spread_features(wp_frame: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Attach prior-five spread form for both teams and their difference."""

    ratings = build_team_spread_ratings(raw)
    possession = ratings.rename(
        columns={
            "team": "posteam",
            "prior_games": "posteam_spread_prior_games",
            "spread_form": "posteam_spread_form",
        }
    )
    opponent = ratings.rename(
        columns={
            "team": "defteam",
            "prior_games": "opponent_spread_prior_games",
            "spread_form": "opponent_spread_form",
        }
    )
    keys = ["game_id", "season", "week"]
    frame = wp_frame.merge(
        possession,
        on=[*keys, "posteam"],
        how="left",
        validate="many_to_one",
    ).merge(
        opponent,
        on=[*keys, "defteam"],
        how="left",
        validate="many_to_one",
    )
    frame["relative_spread_form"] = (
        frame["posteam_spread_form"] - frame["opponent_spread_form"]
    )
    frame = frame.loc[
        frame["posteam_spread_prior_games"].eq(5)
        & frame["opponent_spread_prior_games"].eq(5)
    ].dropna(subset=TEAM_SPREAD_FORM_FEATURES)
    game_rows = frame.groupby("game_id")["play_id"].transform("count")
    frame["game_weight"] = 1.0 / game_rows
    return frame.reset_index(drop=True)


def build_team_epa_ratings(raw: pd.DataFrame) -> pd.DataFrame:
    """Build play-weighted, five-game EPA ratings frozen before each game."""

    required = {
        "game_id",
        "season",
        "week",
        "posteam",
        "defteam",
        "play_type",
        "epa",
        "play_deleted",
        "aborted_play",
    }
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"Missing team EPA source columns: {missing}")

    plays = raw.loc[
        raw["play_type"].isin(["pass", "run"])
        & raw["epa"].notna()
        & raw["posteam"].notna()
        & raw["defteam"].notna()
        & raw["play_deleted"].fillna(0).eq(0)
        & raw["aborted_play"].fillna(0).eq(0)
    ].copy()

    offense = (
        plays.groupby(["game_id", "season", "week", "posteam"], as_index=False)
        .agg(offense_epa_sum=("epa", "sum"), offense_plays=("epa", "count"))
        .rename(columns={"posteam": "team"})
    )
    defense = (
        plays.groupby(["game_id", "season", "week", "defteam"], as_index=False)
        .agg(defense_epa_sum=("epa", "sum"), defense_plays=("epa", "count"))
        .rename(columns={"defteam": "team"})
    )
    games = offense.merge(
        defense,
        on=["game_id", "season", "week", "team"],
        how="outer",
        validate="one_to_one",
    ).sort_values(["team", "season", "week", "game_id"])

    grouping = games.groupby(["team", "season"], sort=False)
    for column in [
        "offense_epa_sum",
        "offense_plays",
        "defense_epa_sum",
        "defense_plays",
    ]:
        games[f"prior5_{column}"] = grouping[column].transform(
            lambda values: values.shift(1).rolling(5, min_periods=5).sum()
        )

    games["offense_epa"] = (
        games["prior5_offense_epa_sum"] / games["prior5_offense_plays"]
    )
    games["defense_epa_allowed"] = (
        games["prior5_defense_epa_sum"] / games["prior5_defense_plays"]
    )
    games["prior_games"] = grouping.cumcount().clip(upper=5)
    return games.loc[
        :, [
            "game_id",
            "season",
            "week",
            "team",
            "prior_games",
            "offense_epa",
            "defense_epa_allowed",
        ]
    ]


def add_team_epa_features(wp_frame: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Attach both teams' frozen EPA ratings and keep mutually eligible games."""

    ratings = build_team_epa_ratings(raw)
    possession = ratings.rename(
        columns={
            "team": "posteam",
            "prior_games": "posteam_prior_games",
            "offense_epa": "posteam_offense_epa",
            "defense_epa_allowed": "posteam_defense_epa_allowed",
        }
    )
    opponent = ratings.rename(
        columns={
            "team": "defteam",
            "prior_games": "opponent_prior_games",
            "offense_epa": "opponent_offense_epa",
            "defense_epa_allowed": "opponent_defense_epa_allowed",
        }
    )
    keys = ["game_id", "season", "week"]
    frame = wp_frame.merge(
        possession,
        on=[*keys, "posteam"],
        how="left",
        validate="many_to_one",
    ).merge(
        opponent,
        on=[*keys, "defteam"],
        how="left",
        validate="many_to_one",
    )
    frame["posteam_epa_matchup_edge"] = (
        frame["posteam_offense_epa"] - frame["opponent_defense_epa_allowed"]
    )
    frame["opponent_epa_matchup_edge"] = (
        frame["opponent_offense_epa"] - frame["posteam_defense_epa_allowed"]
    )
    frame = frame.loc[
        frame["posteam_prior_games"].eq(5)
        & frame["opponent_prior_games"].eq(5)
    ].dropna(subset=[*TEAM_EPA_COMPONENTS, *TEAM_EPA_FEATURES])

    game_rows = frame.groupby("game_id")["play_id"].transform("count")
    frame["game_weight"] = 1.0 / game_rows
    return frame.reset_index(drop=True)


def build_wp_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Create one auditable, pre-play training row for each valid game state.

    `result` is the final home margin supplied with nflverse schedule metadata.
    It is used only to create the target and is never retained as a feature.
    Tied games are excluded from Version 1.
    """

    missing = sorted(set(RAW_COLUMNS).difference(raw.columns))
    if missing:
        raise ValueError(f"Missing nflverse columns: {missing}")

    frame = raw.copy()
    frame = frame.loc[
        frame["game_id"].notna()
        & frame["play_id"].notna()
        & frame["posteam"].notna()
        & frame["posteam_type"].isin(["home", "away"])
        & frame["down"].between(1, 4)
        & frame["result"].notna()
        & frame["result"].ne(0)
        & frame["play"].eq(1)
        & frame["play_deleted"].fillna(0).eq(0)
        & frame["aborted_play"].fillna(0).eq(0)
    ].copy()

    frame["home_possession"] = frame["posteam_type"].eq("home").astype("int8")
    frame["possession_spread"] = np.where(
        frame["home_possession"].eq(1),
        frame["spread_line"],
        -frame["spread_line"],
    )
    frame["pregame_total"] = frame["total_line"]
    frame["possession_team_won"] = np.where(
        frame["home_possession"].eq(1),
        frame["result"].gt(0),
        frame["result"].lt(0),
    ).astype("int8")

    required = ["game_id", "play_id", "season", "week", *WP_FEATURES]
    frame = frame.dropna(subset=required)
    if frame.duplicated(["game_id", "play_id"]).any():
        raise ValueError("WP frame contains duplicate game/play rows")

    game_rows = frame.groupby("game_id")["play_id"].transform("count")
    frame["game_weight"] = 1.0 / game_rows

    output_columns = [
        "game_id",
        "play_id",
        "season",
        "week",
        "season_type",
        "posteam",
        "defteam",
        *WP_FEATURES,
        "possession_team_won",
        "game_weight",
    ]
    return frame.loc[:, output_columns].sort_values(
        ["season", "week", "game_id", "play_id"]
    ).reset_index(drop=True)


def load_wp_frame_from_sqlite(
    database_path: str | Path,
    *,
    start_season: int = 2016,
    end_season: int = 2025,
    table: str = "nfl_data_1",
    include_team_epa: bool = False,
    include_spread_form: bool = False,
    include_third_down: bool = False,
) -> pd.DataFrame:
    """Read only the required columns from a local nflverse SQLite table."""

    path = Path(database_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if not table.replace("_", "").isalnum():
        raise ValueError("table must contain only letters, digits, and underscores")

    selected = ", ".join(f'"{column}"' for column in RAW_COLUMNS)
    query = f"""
        SELECT {selected}
        FROM "{table}"
        WHERE season BETWEEN ? AND ?
    """
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        raw = pd.read_sql_query(query, connection, params=(start_season, end_season))
    finally:
        connection.close()
    frame = build_wp_frame(raw)
    if include_team_epa:
        frame = add_team_epa_features(frame, raw)
    if include_spread_form:
        frame = add_team_spread_features(frame, raw)
    if include_third_down:
        frame = add_team_third_down_features(frame, raw)
    return frame
