"""Estimate game-clock time consumed by made, missed, and blocked field goals."""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd


COLUMNS = [
    "game_id", "play_id", "season", "qtr", "quarter_seconds_remaining",
    "play", "kickoff_attempt", "field_goal_attempt", "field_goal_result", "kick_distance",
    "play_deleted", "aborted_play", "desc",
]


def load(database: Path) -> pd.DataFrame:
    connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
    try:
        selected = ", ".join(f'"{column}"' for column in COLUMNS)
        return pd.read_sql_query(
            f"SELECT {selected} FROM nfl_data_1 WHERE season BETWEEN 2016 AND 2025",
            connection,
        )
    finally:
        connection.close()


def attach_next_play(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values(["game_id", "play_id"]).copy()
    valid = (
        (
            frame["play"].fillna(0).eq(1)
            | frame["kickoff_attempt"].fillna(0).eq(1)
        )
        & frame["quarter_seconds_remaining"].notna()
        & frame["play_deleted"].fillna(0).eq(0)
        & frame["aborted_play"].fillna(0).eq(0)
    )

    def following(values: pd.Series) -> pd.Series:
        return values.where(valid.loc[values.index]).shift(-1).bfill()

    frame["next_qtr"] = frame.groupby("game_id", group_keys=False)["qtr"].transform(following)
    frame["next_quarter_seconds"] = frame.groupby("game_id", group_keys=False)[
        "quarter_seconds_remaining"
    ].transform(following)
    return frame


def build_duration_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    frame = attach_next_play(raw)
    fg = frame.loc[
        frame["field_goal_attempt"].fillna(0).eq(1)
        & frame["field_goal_result"].isin(["made", "missed", "blocked"])
        & frame["play_deleted"].fillna(0).eq(0)
        & frame["aborted_play"].fillna(0).eq(0)
        & frame["quarter_seconds_remaining"].notna()
    ].copy()
    same_period = fg["next_qtr"].eq(fg["qtr"])
    later_period = fg["next_qtr"].gt(fg["qtr"])
    no_next_near_end = fg["next_qtr"].isna() & fg["quarter_seconds_remaining"].le(15)
    fg["duration"] = np.select(
        [same_period, later_period | no_next_near_end],
        [
            fg["quarter_seconds_remaining"] - fg["next_quarter_seconds"],
            fg["quarter_seconds_remaining"],
        ],
        default=np.nan,
    )
    raw_rows = len(fg)
    invalid = fg["duration"].isna() | ~fg["duration"].between(0, 30)
    diagnostics = {
        "field_goal_rows": raw_rows,
        "usable_rows": int((~invalid).sum()),
        "excluded_missing_or_implausible": int(invalid.sum()),
    }
    return fg.loc[~invalid].copy(), diagnostics


def summarize(group: pd.DataFrame) -> dict:
    duration = group["duration"]
    counts = duration.value_counts().sort_index()
    return {
        "rows": len(group),
        "mean": float(duration.mean()), "median": float(duration.median()),
        "mode": int(counts.idxmax()),
        "q10": float(duration.quantile(.10)), "q25": float(duration.quantile(.25)),
        "q75": float(duration.quantile(.75)), "q90": float(duration.quantile(.90)),
        "exact_seconds": {str(int(k)): int(v) for k, v in counts.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/fg_play_duration.json"))
    args = parser.parse_args()
    frame, diagnostics = build_duration_frame(load(args.database))
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "method": "snap clock minus next valid play clock; period-ending plays use time remaining",
        "diagnostics": diagnostics,
        "by_result": {
            result: summarize(group)
            for result, group in frame.groupby("field_goal_result")
        },
        "by_result_and_distance": {
            result: {
                band: summarize(band_frame)
                for band, band_frame in group.assign(
                    distance_band=pd.cut(
                        group["kick_distance"], [-np.inf, 39, 49, 59, np.inf],
                        labels=["under_40", "40_49", "50_59", "60_plus"],
                    )
                ).groupby("distance_band", observed=True)
            }
            for result, group in frame.groupby("field_goal_result")
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
