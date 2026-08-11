"""Refit only the selected capped-yardline production go model."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from scripts.train_go_three_class import THREE_CLASSES
from src.go_model.data import GO_MARKET_FEATURES, load_go_frame_from_sqlite
from src.go_model.training import OneStageLogistic
from src.production_models import HybridGoModel


PRODUCTION_FEATURES = [*GO_MARKET_FEATURES, "ydstogo_band"]


def make_target(frame):
    original = frame["outcome_class"].copy()
    frame = frame.copy()
    frame["outcome_class"] = "failed"
    frame.loc[frame["converted"].eq(1), "outcome_class"] = "converted_non_touchdown"
    frame.loc[original.eq("touchdown"), "outcome_class"] = "touchdown"
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/go_model.joblib"))
    args = parser.parse_args()

    frame = make_target(load_go_frame_from_sqlite(
        args.database, start_season=2016, end_season=2025,
    ))
    frame["yardline_100"] = frame["yardline_100"].clip(upper=50)
    frame["ydstogo_band"] = frame["ydstogo"].map(
        lambda value: "1_5" if value <= 5 else "6_9" if value <= 9 else "10_plus"
    )
    global_model = OneStageLogistic(
        PRODUCTION_FEATURES, THREE_CLASSES, C=.3, penalty="l1",
    ).fit(frame)
    short_model = OneStageLogistic(
        PRODUCTION_FEATURES, THREE_CLASSES, C=.3, penalty="l1",
    ).fit(frame.loc[frame["ydstogo"].le(2)])
    artifact = HybridGoModel(
        global_model, short_model, tuple(THREE_CLASSES),
        yardline_100_cap=50, use_ydstogo_band=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.output)
    print(f"Saved capped-yardline go model to {args.output}")


if __name__ == "__main__":
    main()
