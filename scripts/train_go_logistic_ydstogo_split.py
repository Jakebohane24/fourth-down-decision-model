"""Compare global logistic with two models split near median yards to go."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts.train_go_three_class import THREE_CLASSES, THREE_CLASS_CONVERTED
from src.go_model.data import GO_MARKET_FEATURES, load_go_frame_from_sqlite
from src.go_model.evaluation import outcome_metrics
from src.go_model.training import OneStageBoosted, OneStageLogistic
from src.wp.training import SeasonSplit, split_frame


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/go_logistic_ydstogo_split.json")
    )
    return parser.parse_args()


def make_target(frame):
    original = frame["outcome_class"].copy()
    frame = frame.copy()
    frame["outcome_class"] = "failed"
    frame.loc[frame["converted"].eq(1), "outcome_class"] = "converted_non_touchdown"
    frame.loc[original.eq("touchdown"), "outcome_class"] = "touchdown"
    return frame


def metrics(frame, probabilities):
    return outcome_metrics(frame, probabilities, THREE_CLASSES, THREE_CLASS_CONVERTED)


def best_cutoff(train):
    values = sorted(train["ydstogo"].unique())[:-1]
    return min(
        values,
        key=lambda cutoff: abs(
            int(train["ydstogo"].le(cutoff).sum())
            - int(train["ydstogo"].gt(cutoff).sum())
        ),
    )


def evaluate(frame, probabilities, cutoff):
    short = frame["ydstogo"].le(cutoff).to_numpy()
    return {
        "all_plays": metrics(frame, probabilities),
        "shorter_distance": metrics(frame.loc[short], probabilities[short]),
        "longer_distance": metrics(frame.loc[~short], probabilities[~short]),
    }


def routed_predictions(short_model, long_model, frame, cutoff):
    short = frame["ydstogo"].le(cutoff).to_numpy()
    probabilities = np.full((len(frame), len(THREE_CLASSES)), np.nan)
    probabilities[short] = short_model.predict_proba(frame.loc[short])
    probabilities[~short] = long_model.predict_proba(frame.loc[~short])
    return probabilities


def hybrid_predictions(short_model, global_model, frame, cutoff):
    """Use the short specialist through two yards and global model otherwise."""

    short = frame["ydstogo"].le(cutoff).to_numpy()
    probabilities = global_model.predict_proba(frame)
    probabilities[short] = short_model.predict_proba(frame.loc[short])
    return probabilities


def main():
    args = parse_args()
    frame = make_target(
        load_go_frame_from_sqlite(args.database, start_season=2016, end_season=2025)
    )
    partitions = split_frame(
        frame,
        SeasonSplit(train_through=2022, validation_season=2023, test_seasons=(2024, 2025)),
    )
    cutoff = float(best_cutoff(partitions["train"]))
    short_train = partitions["train"].loc[partitions["train"]["ydstogo"].le(cutoff)]
    long_train = partitions["train"].loc[partitions["train"]["ydstogo"].gt(cutoff)]
    global_model = OneStageLogistic(GO_MARKET_FEATURES, THREE_CLASSES).fit(partitions["train"])
    short_model = OneStageLogistic(GO_MARKET_FEATURES, THREE_CLASSES).fit(short_train)
    long_model = OneStageLogistic(GO_MARKET_FEATURES, THREE_CLASSES).fit(long_train)
    xgboost_model = OneStageBoosted(
        "xgboost", GO_MARKET_FEATURES, THREE_CLASSES
    ).fit(partitions["train"])
    catboost_model = OneStageBoosted(
        "catboost", GO_MARKET_FEATURES, THREE_CLASSES
    ).fit(partitions["train"])

    reports = {
        "global_logistic": {},
        "ydstogo_split_logistic": {},
        "short_specialist_hybrid": {},
        "global_xgboost": {},
        "global_catboost": {},
    }
    for partition_name in ["validation", "test"]:
        partition = partitions[partition_name]
        reports["global_logistic"][partition_name] = evaluate(
            partition, global_model.predict_proba(partition), cutoff
        )
        reports["ydstogo_split_logistic"][partition_name] = evaluate(
            partition, routed_predictions(short_model, long_model, partition, cutoff), cutoff
        )
        reports["short_specialist_hybrid"][partition_name] = evaluate(
            partition,
            hybrid_predictions(short_model, global_model, partition, cutoff),
            cutoff,
        )
        reports["global_xgboost"][partition_name] = evaluate(
            partition, xgboost_model.predict_proba(partition), cutoff
        )
        reports["global_catboost"][partition_name] = evaluate(
            partition, catboost_model.predict_proba(partition), cutoff
        )
    for name in reports:
        reports[name]["test_by_season"] = {}
    for season, partition in partitions["test"].groupby("season"):
        key = str(int(season))
        reports["global_logistic"]["test_by_season"][key] = evaluate(
            partition, global_model.predict_proba(partition), cutoff
        )
        reports["ydstogo_split_logistic"]["test_by_season"][key] = evaluate(
            partition, routed_predictions(short_model, long_model, partition, cutoff), cutoff
        )
        reports["short_specialist_hybrid"]["test_by_season"][key] = evaluate(
            partition,
            hybrid_predictions(short_model, global_model, partition, cutoff),
            cutoff,
        )
        reports["global_xgboost"]["test_by_season"][key] = evaluate(
            partition, xgboost_model.predict_proba(partition), cutoff
        )
        reports["global_catboost"]["test_by_season"][key] = evaluate(
            partition, catboost_model.predict_proba(partition), cutoff
        )

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_go_logistic_ydstogo_split",
        "cutoff_ydstogo": cutoff,
        "cutoff_selection": "training-only cutoff minimizing row-count imbalance",
        "regions": {
            "shorter_distance": f"ydstogo <= {cutoff:g}",
            "longer_distance": f"ydstogo > {cutoff:g}",
        },
        "training_rows": {
            "global": len(partitions["train"]),
            "shorter_distance": len(short_train),
            "longer_distance": len(long_train),
        },
        "models": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
