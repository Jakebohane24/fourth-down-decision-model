"""Compare hierarchical and direct 11-class go-outcome distributions."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts.train_go_conditional_yardage import (
    CONVERSION_CLASSES,
    FAILURE_CLASSES,
    label_conversion,
    label_failure,
)
from scripts.train_go_three_class import THREE_CLASSES
from src.go_model.data import GO_MARKET_FEATURES, load_go_frame_from_sqlite
from src.go_model.evaluation import outcome_metrics
from src.go_model.training import OneStageBoosted, OneStageLogistic
from src.wp.training import SeasonSplit, split_frame


FINAL_CLASSES = [*FAILURE_CLASSES, *CONVERSION_CLASSES, "touchdown"]
FINAL_CONVERTED = {*CONVERSION_CLASSES, "touchdown"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/go_hierarchical_vs_single.json"),
    )
    return parser.parse_args()


def make_final_target(frame):
    failure = label_failure(frame).set_index(["game_id", "play_id"])["outcome_class"]
    conversion = label_conversion(frame).set_index(["game_id", "play_id"])["outcome_class"]
    final = frame.copy().set_index(["game_id", "play_id"])
    final["outcome_class"] = None
    final.loc[failure.index, "outcome_class"] = failure
    final.loc[conversion.index, "outcome_class"] = conversion
    touchdown = frame.set_index(["game_id", "play_id"])["outcome_class"].eq("touchdown")
    final.loc[touchdown, "outcome_class"] = "touchdown"
    return final.dropna(subset=["outcome_class"]).reset_index()


def top_target(frame):
    result = frame.copy()
    result["outcome_class"] = "failed"
    result.loc[result["converted"].eq(1), "outcome_class"] = "converted_non_touchdown"
    result.loc[result["outcome_class"].isin(CONVERSION_CLASSES), "outcome_class"] = (
        "converted_non_touchdown"
    )
    result.loc[frame["outcome_class"].eq("touchdown"), "outcome_class"] = "touchdown"
    return result


def fit_hierarchy(train):
    top = top_target(train)
    global_model = OneStageLogistic(
        GO_MARKET_FEATURES, THREE_CLASSES, C=0.3, penalty="l1"
    ).fit(top)
    specialist = OneStageLogistic(
        GO_MARKET_FEATURES, THREE_CLASSES, C=0.3, penalty="l1"
    ).fit(top.loc[top["ydstogo"].le(2)])
    failure_model = OneStageBoosted(
        "catboost", GO_MARKET_FEATURES, FAILURE_CLASSES
    ).fit(train.loc[train["outcome_class"].isin(FAILURE_CLASSES)])
    conversion_model = OneStageBoosted(
        "catboost", GO_MARKET_FEATURES, CONVERSION_CLASSES
    ).fit(train.loc[train["outcome_class"].isin(CONVERSION_CLASSES)])
    return global_model, specialist, failure_model, conversion_model


def hierarchy_probabilities(models, frame):
    global_model, specialist, failure_model, conversion_model = models
    top_frame = top_target(frame)
    top_probabilities = global_model.predict_proba(top_frame)
    short = frame["ydstogo"].le(2).to_numpy()
    top_probabilities[short] = specialist.predict_proba(top_frame.loc[short])
    top_positions = {name: index for index, name in enumerate(THREE_CLASSES)}
    failure_probabilities = failure_model.predict_proba(frame)
    conversion_probabilities = conversion_model.predict_proba(frame)
    combined = np.zeros((len(frame), len(FINAL_CLASSES)))
    combined[:, : len(FAILURE_CLASSES)] = (
        top_probabilities[:, top_positions["failed"], None] * failure_probabilities
    )
    conversion_start = len(FAILURE_CLASSES)
    conversion_end = conversion_start + len(CONVERSION_CLASSES)
    combined[:, conversion_start:conversion_end] = (
        top_probabilities[:, top_positions["converted_non_touchdown"], None]
        * conversion_probabilities
    )
    combined[:, -1] = top_probabilities[:, top_positions["touchdown"]]
    return combined


def metrics(frame, probabilities):
    return outcome_metrics(frame, probabilities, FINAL_CLASSES, FINAL_CONVERTED)


def evaluate_architectures(partitions):
    hierarchy = fit_hierarchy(partitions["train"])
    direct_models = {
        "direct_logistic": OneStageLogistic(GO_MARKET_FEATURES, FINAL_CLASSES),
        "direct_xgboost": OneStageBoosted("xgboost", GO_MARKET_FEATURES, FINAL_CLASSES),
        "direct_catboost": OneStageBoosted("catboost", GO_MARKET_FEATURES, FINAL_CLASSES),
    }
    for model in direct_models.values():
        model.fit(partitions["train"])

    models = {"hierarchical": {}}
    models.update({name: {} for name in direct_models})
    for partition_name in ["validation", "test"]:
        frame = partitions[partition_name]
        models["hierarchical"][partition_name] = metrics(
            frame, hierarchy_probabilities(hierarchy, frame)
        )
        for name, model in direct_models.items():
            models[name][partition_name] = metrics(frame, model.predict_proba(frame))
    for report in models.values():
        report["test_by_season"] = {}
    for season, frame in partitions["test"].groupby("season"):
        key = str(int(season))
        models["hierarchical"]["test_by_season"][key] = metrics(
            frame, hierarchy_probabilities(hierarchy, frame)
        )
        for name, model in direct_models.items():
            models[name]["test_by_season"][key] = metrics(
                frame, model.predict_proba(frame)
            )
    return models


def main():
    args = parse_args()
    frame = make_final_target(
        load_go_frame_from_sqlite(args.database, start_season=2016, end_season=2025)
    )
    partitions = split_frame(
        frame,
        SeasonSplit(train_through=2022, validation_season=2023, test_seasons=(2024, 2025)),
    )
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_go_hierarchical_vs_single_stage",
        "final_classes": FINAL_CLASSES,
        "partition_rows": {name: len(value) for name, value in partitions.items()},
        "models": evaluate_architectures(partitions),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
