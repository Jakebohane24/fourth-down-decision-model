"""Compare the full Stage-1 go model with a physical-feature specification."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from scripts.train_go_three_class import THREE_CLASSES
from src.go_model.data import GO_MARKET_FEATURES, load_go_frame_from_sqlite
from src.go_model.training import OneStageLogistic


REDUCED_FEATURES = ["ydstogo", "yardline_100", "possession_spread"]
FULL_WITH_DISTANCE_BAND_FEATURES = [*GO_MARKET_FEATURES, "ydstogo_band"]


def add_distance_band(frame):
    frame = frame.copy()
    frame["ydstogo_band"] = np.select(
        [frame["ydstogo"].le(5), frame["ydstogo"].le(9)],
        ["1_5", "6_9"], default="10_plus",
    )
    return frame


def three_class_target(frame):
    original = frame["outcome_class"].copy()
    result = frame.copy()
    result["outcome_class"] = "failed"
    result.loc[result["converted"].eq(1), "outcome_class"] = "converted_non_touchdown"
    result.loc[original.eq("touchdown"), "outcome_class"] = "touchdown"
    return result


def fit_hybrid(train, features):
    global_model = OneStageLogistic(
        features, THREE_CLASSES, C=.3, penalty="l1"
    ).fit(train)
    short_model = OneStageLogistic(
        features, THREE_CLASSES, C=.3, penalty="l1"
    ).fit(train.loc[train["ydstogo"].le(2)])
    return global_model, short_model


def predict_hybrid(models, frame):
    global_model, short_model = models
    probabilities = global_model.predict_proba(frame)
    short = frame["ydstogo"].le(2).to_numpy()
    if short.any():
        probabilities[short] = short_model.predict_proba(frame.loc[short])
    return probabilities


def metrics(frame, probabilities):
    target = frame["outcome_class"].to_numpy()
    weights = frame["game_weight"].to_numpy()
    positions = {name: i for i, name in enumerate(THREE_CLASSES)}
    encoded = np.array([positions[name] for name in target])
    conversion_probability = probabilities[:, 1:].sum(axis=1)
    converted = frame["converted"].to_numpy()
    return {
        "rows": len(frame),
        "multiclass_log_loss": float(log_loss(
            encoded, probabilities, labels=range(3), sample_weight=weights,
        )),
        "multiclass_brier": float(np.average(
            np.sum((probabilities-np.eye(3)[encoded])**2, axis=1), weights=weights,
        )),
        "conversion_log_loss": float(log_loss(
            converted, conversion_probability, sample_weight=weights,
        )),
        "conversion_brier": float(np.average(
            (conversion_probability-converted)**2, weights=weights,
        )),
        "mean_conversion_prediction": float(np.average(conversion_probability, weights=weights)),
        "observed_conversion_rate": float(np.average(converted, weights=weights)),
    }


def evaluate_subsets(frame, probabilities):
    masks = {
        "all": np.ones(len(frame), dtype=bool),
        "fourth_and_7": frame["ydstogo"].eq(7).to_numpy(),
        "fourth_and_6_to_8": frame["ydstogo"].between(6, 8).to_numpy(),
        "backed_up_own_20_or_worse": frame["yardline_100"].ge(80).to_numpy(),
        "six_to_eight_backed_up": (
            frame["ydstogo"].between(6, 8) & frame["yardline_100"].ge(80)
        ).to_numpy(),
    }
    return {
        name: metrics(frame.loc[mask], probabilities[mask])
        for name, mask in masks.items() if mask.sum() >= 2
    }


def atlanta_scenario():
    return pd.DataFrame([{
        "ydstogo": 7.0, "yardline_100": 96.0, "possession_spread": -7.5,
        "goal_to_go": 0, "score_differential": 14,
        "game_seconds_remaining": 1920, "half_seconds_remaining": 120,
        "qtr": 2, "posteam_timeouts_remaining": 2,
        "defteam_timeouts_remaining": 3, "home_possession": 1,
        "pregame_total": 48.5,
    }])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/go_reduced_feature_comparison.json"))
    args = parser.parse_args()
    frame = three_class_target(load_go_frame_from_sqlite(args.database))
    frame = add_distance_band(frame)
    train = frame.loc[frame["season"].le(2022)]
    partitions = {
        "validation_2023": frame.loc[frame["season"].eq(2023)],
        "test_2024_2025": frame.loc[frame["season"].isin([2024, 2025])],
    }
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "training_seasons": "2016-2022", "same_hybrid_and_regularization": True,
        "models": {},
    }
    scenario = atlanta_scenario()
    scenario = add_distance_band(scenario)
    specifications = {
        "current_full_context": (GO_MARKET_FEATURES, False),
        "current_full_context_yardline_capped_50": (GO_MARKET_FEATURES, True),
        "capped_yardline_plus_distance_bands": (
            FULL_WITH_DISTANCE_BAND_FEATURES, True,
        ),
        "reduced_physical": (REDUCED_FEATURES, False),
    }
    for name, (features, cap_yardline) in specifications.items():
        model_train = train.copy()
        model_scenario = scenario.copy()
        if cap_yardline:
            model_train["yardline_100"] = model_train["yardline_100"].clip(upper=50)
            model_scenario["yardline_100"] = model_scenario["yardline_100"].clip(upper=50)
        fitted = fit_hybrid(model_train, features)
        report["models"][name] = {
            "features": features, "yardline_100_cap": 50 if cap_yardline else None,
            "partitions": {},
            "atlanta_2025_week_17_conversion_probability": float(
                predict_hybrid(fitted, model_scenario)[:, 1:].sum()
            ),
        }
        for partition_name, partition in partitions.items():
            model_partition = partition.copy()
            if cap_yardline:
                model_partition["yardline_100"] = model_partition["yardline_100"].clip(upper=50)
            probabilities = predict_hybrid(fitted, model_partition)
            report["models"][name]["partitions"][partition_name] = evaluate_subsets(
                partition, probabilities
            )
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
