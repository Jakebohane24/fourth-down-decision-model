"""Audit standard kickoff outcomes under the 2024-2025 dynamic kickoff era."""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd


COLUMNS = [
    "game_id", "play_id", "season", "season_type", "qtr",
    "quarter_seconds_remaining", "play", "down", "posteam", "defteam",
    "yardline_100", "kickoff_attempt", "touchback", "kickoff_out_of_bounds",
    "kickoff_fair_catch", "kickoff_downed", "return_touchdown", "return_yards",
    "fumble_lost", "own_kickoff_recovery", "play_deleted", "aborted_play", "desc",
]


def load(database: Path) -> pd.DataFrame:
    connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
    try:
        selected = ", ".join(f'"{column}"' for column in COLUMNS)
        return pd.read_sql_query(
            f"SELECT {selected} FROM nfl_data_1 WHERE season IN (2024, 2025)", connection,
        )
    finally:
        connection.close()


def attach_following(frame: pd.DataFrame, valid: pd.Series, columns: list[str], prefix: str) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        def following(values: pd.Series) -> pd.Series:
            return values.where(valid.loc[values.index]).shift(-1).bfill()
        result[f"{prefix}{column}"] = result.groupby("game_id", group_keys=False)[column].transform(following)
    return result


def build(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    frame = raw.sort_values(["game_id", "play_id"]).copy()
    clean = frame["play_deleted"].fillna(0).eq(0) & frame["aborted_play"].fillna(0).eq(0)
    scrimmage = clean & frame["play"].fillna(0).eq(1) & frame["down"].notna()
    frame = attach_following(
        frame, scrimmage, ["posteam", "yardline_100", "qtr", "quarter_seconds_remaining"], "next_scrim_",
    )
    football_event = clean & (
        frame["play"].fillna(0).eq(1) | frame["kickoff_attempt"].fillna(0).eq(1)
    ) & frame["quarter_seconds_remaining"].notna()
    frame = attach_following(
        frame, football_event, ["qtr", "quarter_seconds_remaining"], "next_event_",
    )
    description = frame["desc"].fillna("").str.lower()
    kickoff = frame.loc[
        clean & frame["kickoff_attempt"].fillna(0).eq(1)
        & ~description.str.contains("onside", regex=False)
        & frame["own_kickoff_recovery"].fillna(0).eq(0)
    ].copy()
    same_period = kickoff["next_event_qtr"].eq(kickoff["qtr"])
    later_period = kickoff["next_event_qtr"].gt(kickoff["qtr"])
    kickoff["duration"] = np.select(
        [same_period, later_period],
        [
            kickoff["quarter_seconds_remaining"] - kickoff["next_event_quarter_seconds_remaining"],
            kickoff["quarter_seconds_remaining"],
        ], default=np.nan,
    )
    kickoff.loc[~kickoff["duration"].between(0, 30), "duration"] = np.nan
    kickoff["receiving_own_yard"] = 100-kickoff["next_scrim_yardline_100"]
    next_receiver = kickoff["next_scrim_posteam"].eq(kickoff["posteam"])
    touchdown = kickoff["return_touchdown"].fillna(0).eq(1)
    turnover = ~touchdown & kickoff["fumble_lost"].fillna(0).eq(1)
    touchback = ~touchdown & ~turnover & kickoff["touchback"].fillna(0).eq(1)
    placement = ~touchdown & ~turnover & ~touchback & (
        kickoff["kickoff_out_of_bounds"].fillna(0).eq(1)
        | kickoff["desc"].fillna("").str.lower().str.contains("landing zone", regex=False)
    )
    own = kickoff["receiving_own_yard"]
    ordinary = ~touchdown & ~turnover & ~touchback & ~placement & next_receiver
    conditions = [
        touchdown, turnover, touchback, placement,
        ordinary & own.le(20), ordinary & own.gt(20) & own.le(25),
        ordinary & own.gt(25) & own.le(30), ordinary & own.gt(30) & own.le(35),
        ordinary & own.gt(35) & own.le(50), ordinary & own.gt(50),
    ]
    choices = [
        "return_touchdown", "receiving_turnover", "touchback", "boundary_or_landing_zone_placement",
        "return_own_1_20", "return_own_21_25", "return_own_26_30",
        "return_own_31_35", "return_own_36_50", "return_opponent_half",
    ]
    kickoff["outcome"] = np.select(conditions, choices, default="unclassified")
    diagnostics = {
        "raw_clean_kickoffs": int((clean & frame["kickoff_attempt"].fillna(0).eq(1)).sum()),
        "standard_kickoffs": len(kickoff),
        "excluded_onside_or_own_recovery": int(
            (clean & frame["kickoff_attempt"].fillna(0).eq(1)).sum()-len(kickoff)
        ),
        "unclassified": int(kickoff["outcome"].eq("unclassified").sum()),
    }
    return kickoff, diagnostics


def summarize(frame: pd.DataFrame) -> dict:
    total = len(frame)
    result = {"rows": total, "outcomes": {}}
    for outcome, group in frame.groupby("outcome"):
        duration = group["duration"].dropna()
        own = group["receiving_own_yard"].dropna()
        result["outcomes"][outcome] = {
            "count": len(group), "probability": float(len(group)/total),
            "representative_own_yard_median": float(own.median()) if len(own) else None,
            "duration_rows": len(duration),
            "duration_mean": float(duration.mean()) if len(duration) else None,
            "duration_median": float(duration.median()) if len(duration) else None,
            "duration_q25": float(duration.quantile(.25)) if len(duration) else None,
            "duration_q75": float(duration.quantile(.75)) if len(duration) else None,
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/dynamic_kickoff_outcomes.json"))
    args = parser.parse_args()
    frame, diagnostics = build(load(args.database))
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "definition": "standard non-onside kickoffs under the dynamic kickoff era",
        "diagnostics": diagnostics,
        "combined": summarize(frame),
        "by_season": {str(int(year)): summarize(group) for year, group in frame.groupby("season")},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
