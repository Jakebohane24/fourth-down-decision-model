"""Construct point-in-time, non-blocked punt outcomes from nflverse PBP."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


PUNT_FEATURES = [
    "yardline_100", "score_differential", "game_seconds_remaining",
    "half_seconds_remaining", "qtr", "posteam_timeouts_remaining",
    "defteam_timeouts_remaining", "home_possession",
]

PUNT_OUTCOME_CLASSES = [
    "return_touchdown",
    "kicking_team_recovery",
    "touchback",
    "receiving_1_5",
    "receiving_6_10",
    "receiving_11_15",
    "receiving_16_20",
    "receiving_21_30",
    "receiving_31_40",
    "receiving_41_50",
    "receiving_opponent_half",
]

BLOCK_PROBABILITY = 0.005
NORMAL_BLOCK_YARDS_BEHIND_LINE = 14.55

SOURCE_COLUMNS = [
    "game_id", "play_id", "season", "week", "season_type", "posteam_type",
    "posteam", "defteam", "qtr", "down", "yardline_100",
    "game_seconds_remaining", "half_seconds_remaining",
    "posteam_timeouts_remaining", "defteam_timeouts_remaining",
    "score_differential", "punt_attempt", "punt_blocked", "touchback",
    "return_touchdown", "play", "play_deleted", "aborted_play",
]
NEXT_COLUMNS = ["next_posteam", "next_yardline_100", "next_qtr"]
RAW_COLUMNS = [*SOURCE_COLUMNS, *NEXT_COLUMNS]


def add_next_scrimmage_state(raw: pd.DataFrame) -> pd.DataFrame:
    """Attach the next valid pre-snap scrimmage state in each game."""
    frame = raw.sort_values(["game_id", "play_id"]).copy()
    valid = (
        frame["play"].eq(1)
        & frame["down"].notna()
        & frame["play_deleted"].fillna(0).eq(0)
        & frame["aborted_play"].fillna(0).eq(0)
    )

    def following(values: pd.Series) -> pd.Series:
        return values.where(valid.loc[values.index]).shift(-1).bfill()

    frame["next_posteam"] = frame.groupby("game_id", group_keys=False)[
        "posteam"
    ].transform(following)
    frame["next_yardline_100"] = frame.groupby("game_id", group_keys=False)[
        "yardline_100"
    ].transform(following)
    frame["next_qtr"] = frame.groupby("game_id", group_keys=False)["qtr"].transform(
        following
    )
    return frame


def blocked_outcome_probabilities(kicking_own_yard: float) -> dict[str, float]:
    """User-defined conditional distribution given a blocked punt."""
    x = float(np.clip(kicking_own_yard, 0, 100))
    if x <= 50:
        touchdown = 0.50 - 0.005 * x
    elif x < 80:
        touchdown = 0.25 * (80 - x) / 30
    else:
        touchdown = 0.0
    if x <= 20:
        safety = 0.15
    elif x < 35:
        safety = 0.15 * (35 - x) / 15
    else:
        safety = 0.0
    normal = 1.0 - touchdown - safety
    return {
        "blocked_touchdown": touchdown,
        "blocked_safety": safety,
        "blocked_normal": normal,
    }


def apply_block_overlay(
    nonblocked_probabilities: dict[str, float], kicking_own_yard: float
) -> dict[str, float]:
    """Scale learned outcomes to 99.5% and append fixed blocked branches."""
    if set(nonblocked_probabilities) != set(PUNT_OUTCOME_CLASSES):
        raise ValueError("Non-blocked probabilities must contain every punt class")
    if any(value < 0 for value in nonblocked_probabilities.values()):
        raise ValueError("Probabilities cannot be negative")
    total = sum(nonblocked_probabilities.values())
    if not np.isclose(total, 1.0):
        raise ValueError("Non-blocked probabilities must sum to one")
    combined = {
        name: (1.0 - BLOCK_PROBABILITY) * nonblocked_probabilities[name]
        for name in PUNT_OUTCOME_CLASSES
    }
    combined.update({
        name: BLOCK_PROBABILITY * probability
        for name, probability in blocked_outcome_probabilities(
            kicking_own_yard
        ).items()
    })
    return combined


def build_punt_frame(raw: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(RAW_COLUMNS).difference(raw.columns))
    if missing:
        raise ValueError(f"Missing punt-model source columns: {missing}")
    frame = raw.loc[
        raw["game_id"].notna()
        & raw["play_id"].notna()
        & raw["punt_attempt"].fillna(0).eq(1)
        & raw["punt_blocked"].fillna(0).eq(0)
        & raw["posteam_type"].isin(["home", "away"])
        & raw["play_deleted"].fillna(0).eq(0)
        & raw["aborted_play"].fillna(0).eq(0)
    ].copy()
    frame["home_possession"] = frame["posteam_type"].eq("home").astype("int8")

    # Punts crossing halftime or regulation do not have a directly associated
    # next offensive field-position state. Q1->Q2 and Q3->Q4 remain valid.
    valid_period_transition = (
        frame["next_qtr"].eq(frame["qtr"])
        | (frame["qtr"].eq(1) & frame["next_qtr"].eq(2))
        | (frame["qtr"].eq(3) & frame["next_qtr"].eq(4))
    )
    receiving_possession = frame["next_posteam"].eq(frame["defteam"])
    kicking_recovery = frame["next_posteam"].eq(frame["posteam"])
    frame["receiving_yardline_100"] = frame["next_yardline_100"]
    frame["receiving_own_yard"] = 100 - frame["receiving_yardline_100"]

    return_td = frame["return_touchdown"].fillna(0).eq(1)
    touchback = frame["touchback"].fillna(0).eq(1)
    own = frame["receiving_own_yard"]
    ordinary = ~return_td & ~kicking_recovery & ~touchback & receiving_possession
    conditions = [
        return_td,
        ~return_td & kicking_recovery & valid_period_transition,
        ~return_td & ~kicking_recovery & touchback,
        ordinary & valid_period_transition & own.between(0, 5, inclusive="right"),
        ordinary & valid_period_transition & own.gt(5) & own.le(10),
        ordinary & valid_period_transition & own.gt(10) & own.le(15),
        ordinary & valid_period_transition & own.gt(15) & own.le(20),
        ordinary & valid_period_transition & own.gt(20) & own.le(30),
        ordinary & valid_period_transition & own.gt(30) & own.le(40),
        ordinary & valid_period_transition & own.gt(40) & own.le(50),
        ordinary & valid_period_transition & own.gt(50),
    ]
    frame["outcome_class"] = np.select(
        conditions, PUNT_OUTCOME_CLASSES, default=None
    )
    # Touchbacks have an exact receiving state even if the next snap occurs
    # after a period break.
    frame.loc[touchback, "receiving_yardline_100"] = 80.0
    frame.loc[touchback, "receiving_own_yard"] = 20.0
    frame = frame.dropna(
        subset=["game_id", "play_id", "season", *PUNT_FEATURES, "outcome_class"]
    )
    game_rows = frame.groupby("game_id")["play_id"].transform("count")
    frame["game_weight"] = 1.0 / game_rows
    return frame.loc[:, [
        "game_id", "play_id", "season", "week", "season_type", "posteam",
        "defteam", "receiving_yardline_100", "receiving_own_yard",
        *PUNT_FEATURES, "outcome_class", "game_weight",
    ]].reset_index(drop=True)


def load_punt_frame_from_sqlite(
    database_path: str | Path, *, start_season: int = 2016,
    end_season: int = 2025, table: str = "nfl_data_1"
) -> pd.DataFrame:
    path = Path(database_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if not table.replace("_", "").isalnum():
        raise ValueError("table must contain only letters, digits, and underscores")
    selected = ", ".join(f'"{column}"' for column in SOURCE_COLUMNS)
    query = f'SELECT {selected} FROM "{table}" WHERE season BETWEEN ? AND ?'
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        raw = pd.read_sql_query(query, connection, params=(start_season, end_season))
    finally:
        connection.close()
    return build_punt_frame(add_next_scrimmage_state(raw))
