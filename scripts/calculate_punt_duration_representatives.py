"""Calculate fixed punt snap-to-whistle representatives from 2022-23 data."""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.punt_model.data import load_punt_frame_from_sqlite


def rounded_second(value: float) -> int:
    """Conventional half-up rounding for positive play durations."""
    return int(np.floor(value + 0.5))


def load_timestamps(database: Path) -> pd.DataFrame:
    path = database.expanduser().resolve()
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        raw = pd.read_sql_query(
            "SELECT game_id, play_id, time_of_day, end_clock_time "
            "FROM nfl_data_1 WHERE season BETWEEN 2022 AND 2023 AND punt_attempt = 1",
            connection,
        )
    finally:
        connection.close()
    snap = pd.to_datetime(raw["time_of_day"], utc=True, errors="coerce", format="mixed")
    whistle = pd.to_datetime(
        raw["end_clock_time"], utc=True, errors="coerce", format="mixed"
    )
    raw["play_duration_seconds"] = (whistle - snap).dt.total_seconds()
    return raw.loc[
        raw["play_duration_seconds"].between(0.5, 40),
        ["game_id", "play_id", "play_duration_seconds"],
    ]


def representative(frame: pd.DataFrame) -> dict[str, float | int]:
    average = float(frame["play_duration_seconds"].mean())
    return {
        "rows": len(frame),
        "average_seconds": average,
        "representative_seconds": rounded_second(average),
    }


def calculate(database: Path) -> dict:
    punts = load_punt_frame_from_sqlite(database, start_season=2022, end_season=2023)
    punts = punts.merge(
        load_timestamps(database), on=["game_id", "play_id"], how="inner",
        validate="one_to_one",
    )
    overall = representative(punts)
    outcome_representatives = {
        name: representative(group)
        for name, group in punts.groupby("outcome_class")
    }
    crossed = punts.loc[punts["outcome_class"].eq("receiving_opponent_half")].copy()
    crossed["subgroup"] = pd.cut(
        crossed["receiving_own_yard"],
        [50, 60, 70, 100],
        labels=["receiving_51_60", "receiving_61_70", "receiving_71_plus"],
    )
    cross_representatives = {
        str(name): representative(group)
        for name, group in crossed.groupby("subgroup", observed=True)
    }
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "training_seasons": [2022, 2023],
        "definition": "Mean snap-to-whistle wall timestamp difference, rounded half-up.",
        "overall": overall,
        "outcome_representatives": outcome_representatives,
        "cross_midfield_representatives": cross_representatives,
        "recovery_note": (
            "All recovery-fraction branches share kicking_team_recovery duration."
        ),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/punt_duration_representatives.json"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    report = calculate(args.database)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
