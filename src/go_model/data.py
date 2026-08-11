"""Point-in-time fourth-down attempt dataset construction."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.wp.data import TEAM_EPA_FEATURES, add_team_epa_features


GO_FEATURES = [
    "ydstogo",
    "yardline_100",
    "goal_to_go",
    "score_differential",
    "game_seconds_remaining",
    "half_seconds_remaining",
    "qtr",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "home_possession",
]

GO_MARKET_FEATURES = [*GO_FEATURES, "possession_spread", "pregame_total"]

GO_MARKER_DISTANCE_FEATURES = [
    "ydstogo",
    "yards_from_first_down_marker_to_goal",
    *[name for name in GO_FEATURES if name not in {"ydstogo", "yardline_100"}],
    "possession_spread",
    "pregame_total",
]

OUTCOME_CLASSES = [
    "failed_nonpositive",
    "failed_positive",
    "failed_turnover",
    "converted_short",
    "converted_medium",
    "converted_long",
    "touchdown",
]

CONVERTED_CLASSES = {
    "converted_short",
    "converted_medium",
    "converted_long",
    "touchdown",
}

RAW_COLUMNS = [
    "game_id",
    "play_id",
    "season",
    "week",
    "season_type",
    "posteam_type",
    "posteam",
    "defteam",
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
    "yards_gained",
    "play_type",
    "epa",
    "fourth_down_converted",
    "fourth_down_failed",
    "touchdown",
    "interception",
    "fumble_lost",
    "play",
    "play_deleted",
    "aborted_play",
    "time_of_day",
    "end_clock_time",
]


def build_go_frame(raw: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(RAW_COLUMNS).difference(raw.columns))
    if missing:
        raise ValueError(f"Missing go-model source columns: {missing}")
    frame = raw.loc[
        raw["game_id"].notna()
        & raw["play_id"].notna()
        & raw["down"].eq(4)
        & raw["posteam_type"].isin(["home", "away"])
        & raw["play"].eq(1)
        & raw["play_deleted"].fillna(0).eq(0)
        & raw["aborted_play"].fillna(0).eq(0)
        & (
            raw["fourth_down_converted"].fillna(0).eq(1)
            | raw["fourth_down_failed"].fillna(0).eq(1)
        )
    ].copy()
    frame["home_possession"] = frame["posteam_type"].eq("home").astype("int8")
    frame["possession_spread"] = np.where(
        frame["home_possession"].eq(1), frame["spread_line"], -frame["spread_line"]
    )
    frame["pregame_total"] = frame["total_line"]
    frame["yards_from_first_down_marker_to_goal"] = (
        frame["yardline_100"] - frame["ydstogo"]
    ).clip(lower=0)
    converted = frame["fourth_down_converted"].eq(1)
    failed = frame["fourth_down_failed"].eq(1)
    turnover = frame["interception"].fillna(0).eq(1) | frame[
        "fumble_lost"
    ].fillna(0).eq(1)
    excess_yards = frame["yards_gained"] - frame["ydstogo"]
    conditions = [
        failed & turnover,
        failed & frame["yards_gained"].le(0),
        failed,
        converted & frame["touchdown"].fillna(0).eq(1),
        converted & excess_yards.le(3),
        converted & excess_yards.le(14),
        converted,
    ]
    labels = [
        "failed_turnover",
        "failed_nonpositive",
        "failed_positive",
        "touchdown",
        "converted_short",
        "converted_medium",
        "converted_long",
    ]
    frame["outcome_class"] = np.select(conditions, labels, default=None)
    frame["converted"] = converted.astype("int8")
    frame["touchdown_result"] = frame["touchdown"].fillna(0).astype("int8")
    # nflverse mixes timestamps with and without fractional seconds, so pandas'
    # strict single-format inference would silently discard most valid rows.
    snap_time = pd.to_datetime(
        frame["time_of_day"], utc=True, errors="coerce", format="mixed"
    )
    end_time = pd.to_datetime(
        frame["end_clock_time"], utc=True, errors="coerce", format="mixed"
    )
    frame["play_duration_seconds"] = (end_time - snap_time).dt.total_seconds()
    frame.loc[
        ~frame["play_duration_seconds"].between(0.5, 30), "play_duration_seconds"
    ] = np.nan
    frame = frame.dropna(
        subset=["game_id", "play_id", "season", *GO_MARKET_FEATURES, "outcome_class"]
    )
    game_rows = frame.groupby("game_id")["play_id"].transform("count")
    frame["game_weight"] = 1.0 / game_rows
    return frame.loc[
        :,
        [
            "game_id",
            "play_id",
            "season",
            "week",
            "season_type",
            "posteam",
            "defteam",
            "yards_gained",
            "yards_from_first_down_marker_to_goal",
            *GO_MARKET_FEATURES,
            "converted",
            "touchdown_result",
            "play_duration_seconds",
            "outcome_class",
            "game_weight",
        ],
    ].reset_index(drop=True)


def load_go_frame_from_sqlite(
    database_path: str | Path,
    *,
    start_season: int = 2016,
    end_season: int = 2025,
    table: str = "nfl_data_1",
    include_team_epa: bool = False,
) -> pd.DataFrame:
    path = Path(database_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if not table.replace("_", "").isalnum():
        raise ValueError("table must contain only letters, digits, and underscores")
    selected = ", ".join(f'"{column}"' for column in RAW_COLUMNS)
    query = f'SELECT {selected} FROM "{table}" WHERE season BETWEEN ? AND ?'
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        raw = pd.read_sql_query(query, connection, params=(start_season, end_season))
    finally:
        connection.close()
    frame = build_go_frame(raw)
    if include_team_epa:
        frame = add_team_epa_features(frame, raw)
    return frame
