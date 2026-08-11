"""Persistent, versioned index of historical fourth-down model evaluations."""

from __future__ import annotations

import sqlite3
from pathlib import Path


DEFAULT_PREDICTION_DATABASE = Path("data/fourth_down_predictions.sqlite")


SCHEMA = """
CREATE TABLE IF NOT EXISTS fourth_down_predictions (
    game_id TEXT NOT NULL,
    play_id INTEGER NOT NULL,
    model_version TEXT NOT NULL,
    recommendation TEXT NOT NULL CHECK (recommendation IN ('go','field_goal','punt')),
    go_wp REAL NOT NULL,
    field_goal_wp REAL NOT NULL,
    punt_wp REAL NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (game_id, play_id, model_version)
);
CREATE INDEX IF NOT EXISTS prediction_filter_idx
ON fourth_down_predictions (model_version, recommendation, game_id, play_id);
"""


def initialize_prediction_database(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.executescript(SCHEMA)
    return connection
