"""Compare post-whistle runoff models after non-touchdown fourth-down conversions."""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.train_go_duration import (
    DURATION_CLASSES,
    DURATION_FEATURES,
    YARDAGE_CHUNK_FEATURES,
    label_duration,
)
from src.go_model.data import GO_MARKET_FEATURES, load_go_frame_from_sqlite
from src.go_model.training import OneStageBoosted, OneStageLogistic
from src.wp.training import SeasonSplit, split_frame


RUNOFF_CLASSES = [
    "runoff_0_3",
    "runoff_4_15",
    "runoff_16_30",
    "runoff_31_plus",
]
DURATION_CHUNK_FEATURES = [f"duration_chunk_{name}" for name in DURATION_CLASSES]
RUNOFF_FEATURES = [
    *GO_MARKET_FEATURES,
    *YARDAGE_CHUNK_FEATURES,
    *DURATION_CHUNK_FEATURES,
]


def next_scrimmage_states(raw: pd.DataFrame) -> pd.DataFrame:
    """Attach the following valid scrimmage snap within each game."""
    frame = raw.sort_values(["game_id", "play_id"]).copy()
    valid = (
        frame["play"].eq(1)
        & frame["down"].notna()
        & frame["play_deleted"].fillna(0).eq(0)
        & frame["aborted_play"].fillna(0).eq(0)
    )

    def following(values: pd.Series) -> pd.Series:
        return values.where(valid.loc[values.index]).shift(-1).bfill()

    frame["next_snap_game_seconds"] = frame.groupby(
        "game_id", group_keys=False
    )["game_seconds_remaining"].transform(following)
    frame["next_snap_qtr"] = frame.groupby("game_id", group_keys=False)[
        "qtr"
    ].transform(following)
    frame["next_snap_play_id"] = frame.groupby("game_id", group_keys=False)[
        "play_id"
    ].transform(following)

    def following_timeout(values: pd.Series) -> pd.Series:
        timeout_play = values.where(frame.loc[values.index, "timeout"].fillna(0).eq(1))
        return timeout_play.shift(-1).bfill()

    frame["next_timeout_play_id"] = frame.groupby("game_id", group_keys=False)[
        "play_id"
    ].transform(following_timeout)
    frame["timeout_before_next_snap"] = (
        frame["next_timeout_play_id"].notna()
        & frame["next_timeout_play_id"].lt(frame["next_snap_play_id"])
    )
    return frame.loc[:, [
        "game_id", "play_id", "next_snap_game_seconds", "next_snap_qtr",
        "timeout_before_next_snap",
    ]]


def load_next_scrimmage_states(database: Path) -> pd.DataFrame:
    columns = [
        "game_id", "play_id", "season", "qtr", "down", "play",
        "play_deleted", "aborted_play", "game_seconds_remaining",
        "timeout",
    ]
    selected = ", ".join(f'"{column}"' for column in columns)
    path = database.expanduser().resolve()
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        raw = pd.read_sql_query(
            f'SELECT {selected} FROM "nfl_data_1" '
            "WHERE season BETWEEN 2022 AND 2025",
            connection,
        )
    finally:
        connection.close()
    return next_scrimmage_states(raw)


def build_runoff_frame(go_frame: pd.DataFrame, next_states: pd.DataFrame) -> pd.DataFrame:
    frame = label_duration(go_frame).rename(columns={"outcome_class": "duration_chunk"})
    frame = frame.loc[
        frame["converted"].eq(1) & frame["touchdown_result"].eq(0)
    ].merge(next_states, on=["game_id", "play_id"], how="left", validate="one_to_one")
    for name, feature in zip(DURATION_CLASSES, DURATION_CHUNK_FEATURES):
        frame[feature] = frame["duration_chunk"].eq(name).astype("int8")

    frame["whistle_game_seconds"] = (
        frame["game_seconds_remaining"] - frame["play_duration_seconds"]
    )
    frame["total_clock_reduction"] = (
        frame["game_seconds_remaining"] - frame["next_snap_game_seconds"]
    )
    frame["post_whistle_runoff"] = (
        frame["total_clock_reduction"] - frame["play_duration_seconds"]
    ).clip(lower=0)

    same_quarter = frame["next_snap_qtr"].eq(frame["qtr"])
    sensible = frame["post_whistle_runoff"].between(0, 45)
    # When a play ends above 2:00 but the next snap is at/below 2:00, the
    # observed runoff is censored by the mandatory warning. Boundary logic will
    # cap modeled runoff later, so these rows should not teach the free-runoff model.
    warning_censored = (
        frame["qtr"].isin([2, 4])
        & frame["whistle_game_seconds"].mod(1800).gt(120)
        & frame["next_snap_game_seconds"].mod(1800).le(120)
    )
    frame = frame.loc[
        same_quarter
        & sensible
        & ~warning_censored
        & ~frame["timeout_before_next_snap"].fillna(False)
    ].copy()
    runoff = frame["post_whistle_runoff"]
    frame["outcome_class"] = np.select(
        [runoff.le(3), runoff.le(15), runoff.le(30), runoff.gt(30)],
        RUNOFF_CLASSES,
        default=None,
    )
    return frame.dropna(subset=["outcome_class", *RUNOFF_FEATURES])


def metrics(frame, probabilities):
    target = frame["outcome_class"].to_numpy()
    weights = frame["game_weight"].to_numpy()
    positions = {name: index for index, name in enumerate(RUNOFF_CLASSES)}
    target_positions = np.array([positions[name] for name in target])
    observed = np.clip(
        probabilities[np.arange(len(frame)), target_positions], 1e-12, 1
    )
    one_hot = np.column_stack([target == name for name in RUNOFF_CLASSES]).astype(float)
    return {
        "rows": len(frame),
        "multiclass_log_loss": float(np.average(-np.log(observed), weights=weights)),
        "multiclass_brier": float(np.average(
            np.sum((probabilities - one_hot) ** 2, axis=1), weights=weights
        )),
        "class_rows": {name: int((target == name).sum()) for name in RUNOFF_CLASSES},
    }


def evaluate(model, partitions):
    model.fit(partitions["train"])
    return {
        "validation": metrics(
            partitions["validation"], model.predict_proba(partitions["validation"])
        ),
        "test": metrics(partitions["test"], model.predict_proba(partitions["test"])),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/go_conversion_runoff.json")
    )
    return parser.parse_args()


def main():
    args = parse_args()
    go = load_go_frame_from_sqlite(args.database, start_season=2022, end_season=2025)
    frame = build_runoff_frame(go, load_next_scrimmage_states(args.database))
    partitions = split_frame(
        frame,
        SeasonSplit(train_through=2023, validation_season=2024, test_seasons=(2025,)),
    )
    models = {
        "logistic": OneStageLogistic(RUNOFF_FEATURES, RUNOFF_CLASSES),
        "xgboost": OneStageBoosted("xgboost", RUNOFF_FEATURES, RUNOFF_CLASSES),
        "catboost": OneStageBoosted("catboost", RUNOFF_FEATURES, RUNOFF_CLASSES),
    }
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_non_touchdown_conversion_runoff",
        "target_definition": (
            "Game-clock reduction from whistle to next scrimmage snap after a "
            "non-touchdown fourth-down conversion, excluding intervals with a timeout. "
            "Failed attempts have zero runoff by rule."
        ),
        "features": RUNOFF_FEATURES,
        "runoff_classes": RUNOFF_CLASSES,
        "partition_rows": {name: len(value) for name, value in partitions.items()},
        "models": {name: evaluate(model, partitions) for name, model in models.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
