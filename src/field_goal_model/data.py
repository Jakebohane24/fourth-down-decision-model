"""Point-in-time field-goal attempt data construction."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


FG_BLOCK_PROBABILITY = 0.018
RAW_COLUMNS = [
    "game_id", "play_id", "season", "week", "season_type", "kick_distance",
    "field_goal_attempt", "field_goal_result", "kicker_player_id",
    "kicker_player_name", "play_deleted", "aborted_play",
]


def build_field_goal_frame(raw: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(RAW_COLUMNS).difference(raw.columns))
    if missing:
        raise ValueError(f"Missing field-goal source columns: {missing}")
    frame = raw.loc[
        raw["game_id"].notna()
        & raw["play_id"].notna()
        & raw["field_goal_attempt"].fillna(0).eq(1)
        & raw["field_goal_result"].isin(["made", "missed"])
        & raw["kick_distance"].between(15, 75)
        & raw["play_deleted"].fillna(0).eq(0)
        & raw["aborted_play"].fillna(0).eq(0)
    ].copy()
    frame["made"] = frame["field_goal_result"].eq("made").astype("int8")
    return frame.loc[:, [
        "game_id", "play_id", "season", "week", "season_type",
        "kick_distance", "kicker_player_id", "kicker_player_name", "made",
    ]].reset_index(drop=True)


def load_field_goal_frame_from_sqlite(
    database_path: str | Path, *, start_season: int = 2016,
    end_season: int = 2025, table: str = "nfl_data_1",
) -> pd.DataFrame:
    path = Path(database_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if not table.replace("_", "").isalnum():
        raise ValueError("table must contain only letters, digits, and underscores")
    selected = ", ".join(f'"{column}"' for column in RAW_COLUMNS)
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        raw = pd.read_sql_query(
            f'SELECT {selected} FROM "{table}" WHERE season BETWEEN ? AND ?',
            connection, params=(start_season, end_season),
        )
    finally:
        connection.close()
    return build_field_goal_frame(raw)


def apply_block_overlay(unblocked_make_probability: float) -> dict[str, float]:
    if not 0 <= unblocked_make_probability <= 1:
        raise ValueError("Make probability must be between zero and one")
    nonblock = 1 - FG_BLOCK_PROBABILITY
    return {
        "made": nonblock * unblocked_make_probability,
        "missed": nonblock * (1 - unblocked_make_probability),
        "blocked": FG_BLOCK_PROBABILITY,
    }
