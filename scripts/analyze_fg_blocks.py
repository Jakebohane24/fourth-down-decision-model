"""Audit blocked field-goal outcomes and reconstructed next states."""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.punt_model.data import add_next_scrimmage_state


COLUMNS = [
    "game_id", "play_id", "season", "week", "qtr", "play", "down",
    "posteam", "defteam", "yardline_100", "game_seconds_remaining",
    "field_goal_attempt", "field_goal_result", "kick_distance", "touchdown",
    "td_team", "safety", "play_deleted", "aborted_play", "desc",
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


def classify(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = add_next_scrimmage_state(load_next_columns(frame))
    blocks = enriched.loc[
        enriched["field_goal_attempt"].fillna(0).eq(1)
        & enriched["field_goal_result"].eq("blocked")
        & enriched["play_deleted"].fillna(0).eq(0)
        & enriched["aborted_play"].fillna(0).eq(0)
    ].copy()
    valid_transition = (
        blocks["next_qtr"].eq(blocks["qtr"])
        | (blocks["qtr"].eq(1) & blocks["next_qtr"].eq(2))
        | (blocks["qtr"].eq(3) & blocks["next_qtr"].eq(4))
    )
    defense_td = blocks["touchdown"].fillna(0).eq(1) & blocks["td_team"].eq(blocks["defteam"])
    kicking_td = blocks["touchdown"].fillna(0).eq(1) & blocks["td_team"].eq(blocks["posteam"])
    safety = blocks["safety"].fillna(0).eq(1)
    defense_possession = blocks["next_posteam"].eq(blocks["defteam"]) & valid_transition
    kicking_possession = blocks["next_posteam"].eq(blocks["posteam"]) & valid_transition
    conditions = [
        defense_td, kicking_td, safety,
        ~defense_td & ~kicking_td & ~safety & defense_possession,
        ~defense_td & ~kicking_td & ~safety & kicking_possession,
    ]
    choices = [
        "defensive_touchdown", "kicking_touchdown", "safety",
        "defense_possession", "kicking_possession",
    ]
    blocks["outcome"] = np.select(conditions, choices, default="period_or_unknown")
    blocks["next_offense_own_yard"] = 100 - blocks["next_yardline_100"]
    blocks["scrimmage_band"] = pd.cut(
        blocks["yardline_100"], bins=[-np.inf, 19, 29, 39, np.inf],
        labels=["goal_to_19", "20_to_29", "30_to_39", "40_plus"],
    )
    return blocks


def load_next_columns(frame: pd.DataFrame) -> pd.DataFrame:
    # add_next_scrimmage_state requires these names and preserves all others.
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/fg_block_audit.json"))
    args = parser.parse_args()
    blocks = classify(load(args.database))
    counts = blocks["outcome"].value_counts()
    normal = blocks.loc[blocks["outcome"].eq("defense_possession")]
    normal = normal.copy()
    normal["field_position_gain"] = (
        normal["next_offense_own_yard"] - normal["yardline_100"]
    )
    normal["gain_band"] = pd.cut(
        normal["field_position_gain"],
        bins=[-np.inf, 0, 10, 20, 40, np.inf],
        labels=["gain_nonpositive", "gain_1_10", "gain_11_20", "gain_21_40", "gain_41_plus"],
    )
    gain_distribution = {}
    for band, group in normal.groupby("gain_band", observed=True):
        gain_distribution[str(band)] = {
            "count": len(group),
            "probability": float(len(group)/len(normal)),
            "representative_gain_median": float(group["field_position_gain"].median()),
            "mean_gain": float(group["field_position_gain"].mean()),
        }
    by_band = {}
    for band, group in blocks.groupby("scrimmage_band", observed=True):
        band_normal = group.loc[group["outcome"].eq("defense_possession")]
        by_band[str(band)] = {
            "blocks": len(group),
            "outcome_probabilities": {
                name: float((group["outcome"] == name).mean())
                for name in sorted(blocks["outcome"].unique())
            },
            "normal_defense_next_own_yard": {
                "rows": len(band_normal),
                "mean": float(band_normal["next_offense_own_yard"].mean()) if len(band_normal) else None,
                "median": float(band_normal["next_offense_own_yard"].median()) if len(band_normal) else None,
                "q25": float(band_normal["next_offense_own_yard"].quantile(.25)) if len(band_normal) else None,
                "q75": float(band_normal["next_offense_own_yard"].quantile(.75)) if len(band_normal) else None,
            },
        }
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "seasons": [2016, 2025],
        "blocks": len(blocks),
        "outcomes": {
            name: {"count": int(count), "probability": float(count/len(blocks))}
            for name, count in counts.items()
        },
        "normal_defense_next_own_yard": {
            "rows": len(normal), "mean": float(normal["next_offense_own_yard"].mean()),
            "median": float(normal["next_offense_own_yard"].median()),
            "q25": float(normal["next_offense_own_yard"].quantile(.25)),
            "q75": float(normal["next_offense_own_yard"].quantile(.75)),
        },
        "normal_defense_field_position_gain_from_original_scrimmage": {
            "mean": float(normal["field_position_gain"].mean()),
            "median": float(normal["field_position_gain"].median()),
            "distribution": gain_distribution,
        },
        "by_kick_scrimmage_band": by_band,
        "unclassified_examples": blocks.loc[
            blocks["outcome"].eq("period_or_unknown"),
            ["season", "game_id", "play_id", "qtr", "game_seconds_remaining", "desc"],
        ].head(30).to_dict("records"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
